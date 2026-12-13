import asyncio
import os
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from uuid import uuid4

import asyncpg
import pytest
from mcp import ClientSession
from mcp.client.stdio import stdio_client
from test_integration import database as database

from app.access_policy import REMINDER_CONFIRMATION
from app.db import create_pool
from app.reminder_client import ReminderMCPClient, reminder_server_parameters
from app.reminder_time import ReminderQuery
from app.reminders import ReminderActions, ReminderWriter
from app.storage import Repository
from app.tool_contracts import ToolDataError

pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(
        os.environ.get("RUN_INTEGRATION") != "1", reason="Требуется PostgreSQL Docker"
    ),
]

BOT = 123456789
OWNER = 41


def future():
    return (datetime.now(UTC) + timedelta(days=1)).replace(microsecond=0).isoformat()


async def test_two_connections_race_through_postgres_and_real_mcp(database):
    settings, *_ = database
    async with await create_pool(settings) as first, await create_pool(settings) as second:
        await Repository(first, settings).initialize()
        a = ReminderActions(first, settings.bot_token)
        b = ReminderActions(second, settings.bot_token)
        writer = ReminderMCPClient(reminder_server_parameters(settings))
        at = future()
        proposals = await asyncio.gather(
            a.prepare(BOT, 1, OWNER, "проверить", at), b.prepare(BOT, 1, OWNER, "проверить", at)
        )
        assert proposals[0] == proposals[1]
        assert await first.fetchval("SELECT count(*) FROM pending_reminders") == 1
        assert await first.fetchval("SELECT count(*) FROM reminders") == 0
        action = proposals[0].id
        grants = await asyncio.gather(
            a.decide(BOT, OWNER, action, confirm=True), b.decide(BOT, OWNER, action, confirm=True)
        )
        assert grants[0] == grants[1]
        assert await first.fetchval("SELECT proof_hash FROM pending_reminders") not in (
            grants[0].metadata.values()
        )
        results = await asyncio.gather(
            *(writer.consume(grant, access=REMINDER_CONFIRMATION) for grant in grants)
        )
        assert {receipt.created for receipt in results} == {True, False}
        assert results[0].reminder_id == results[1].reminder_id
        assert results[0].remind_at == datetime.fromisoformat(at)
        assert results[0].timezone == "UTC+00:00"
        assert (
            await second.fetchval("SELECT count(*) FROM reminders WHERE owner_id = $1", OWNER) == 1
        )
        assert await second.fetchval("SELECT state FROM pending_reminders") == "completed"

    # A new bot instance reconstructs the same proof and retrieves the saved outcome.
    async with await create_pool(settings) as restarted:
        actions = ReminderActions(restarted, settings.bot_token)
        replay = await writer.consume(
            await actions.decide(BOT, OWNER, action, confirm=True), access=REMINDER_CONFIRMATION
        )
        assert not replay.created
        assert replay.reminder_id == results[0].reminder_id


async def test_ownership_supersession_cancel_and_expiry(database):
    settings, *_ = database
    async with await create_pool(settings) as pool:
        await Repository(pool, settings).initialize()
        actions = ReminderActions(pool, settings.bot_token)
        at = future()
        await actions.set_timezone(OWNER, "UTC")
        assert await actions.timezone_for(OWNER + 1) is None
        first = await actions.prepare(BOT, 5, OWNER, "старое", at)
        second = await actions.prepare(BOT, 6, OWNER, "новое", at)
        assert first.id != second.id
        assert (await actions.prepare(BOT, 5, OWNER, "повтор", at)).state == "cancelled"
        for bot_id, owner, action, confirm in (
            (BOT, OWNER, first.id, True),
            (BOT + 1, OWNER, second.id, True),
            (BOT, OWNER + 1, second.id, True),
            (BOT, OWNER + 1, second.id, False),
            (BOT, OWNER, uuid4(), True),
        ):
            with pytest.raises(ToolDataError) as denied:
                await actions.decide(bot_id, owner, action, confirm=confirm)
            assert denied.value.code == "confirmation_denied"
        with pytest.raises(ToolDataError) as denied:
            await actions.prepare(BOT, 6, OWNER + 1, "чужое", at)
        assert denied.value.code == "confirmation_denied"
        assert await actions.decide(BOT, OWNER, second.id, confirm=False) is None
        assert await actions.decide(BOT, OWNER, second.id, confirm=False) is None

        third = await actions.prepare(BOT, 7, OWNER, "просроченное", at)
        await pool.execute(
            "UPDATE pending_reminders SET expires_at = clock_timestamp() WHERE id = $1", third.id
        )
        with pytest.raises(ToolDataError) as expired:
            await actions.decide(BOT, OWNER, third.id, confirm=True)
        assert expired.value.code == "confirmation_expired"
        assert (
            await pool.fetchval("SELECT state FROM pending_reminders WHERE id = $1", third.id)
            == "expired"
        )
        assert (await actions.prepare(BOT, 7, OWNER, "повтор", at)).state == "expired"
        assert await pool.fetchval("SELECT count(*) FROM reminders") == 0


async def test_worker_rejects_missing_forged_and_altered_proof_and_has_limited_role(database):
    settings, *_ = database
    async with await create_pool(settings) as pool:
        await Repository(pool, settings).initialize()
        await pool.execute(
            """
            CREATE ROLE reminder_worker LOGIN PASSWORD 'test-worker-password';
            GRANT USAGE ON SCHEMA public TO reminder_worker;
            GRANT EXECUTE ON FUNCTION public.consume_reminder(uuid, text, text, timestamptz)
            TO reminder_worker;
            """
        )
        limited = replace(
            settings, postgres_user="reminder_worker", postgres_password="test-worker-password"
        )
        actions = ReminderActions(pool, settings.bot_token)
        at = future()
        proposal = await actions.prepare(BOT, 1, OWNER, "оригинал", at)
        query = ReminderQuery(text="оригинал", remind_at=at)
        async with await create_pool(limited) as worker:
            with pytest.raises(asyncpg.InsufficientPrivilegeError):
                await worker.fetchval("SELECT proof_hash FROM pending_reminders")
            with pytest.raises(asyncpg.InsufficientPrivilegeError):
                await worker.execute("UPDATE pending_reminders SET state = 'cancelled'")
            writer = ReminderWriter(worker)
            for meta in (
                None,
                {"actor_id": OWNER},
                {
                    "itmo.reminder/action": str(proposal.id),
                    "itmo.reminder/proof": "0" * 64,
                },
            ):
                with pytest.raises(ToolDataError) as denied:
                    await writer.consume(query, meta)
                assert denied.value.code == "confirmation_denied"
            grant = await actions.decide(BOT, OWNER, proposal.id, confirm=True)
            with pytest.raises(ToolDataError) as denied:
                await writer.consume(ReminderQuery(text="подмена", remind_at=at), grant.metadata)
            assert denied.value.code == "confirmation_denied"
            assert await pool.fetchval("SELECT count(*) FROM reminders") == 0

        configured = replace(
            settings,
            mcp_postgres_user=limited.postgres_user,
            mcp_postgres_password=limited.postgres_password,
        )
        parameters = reminder_server_parameters(configured)
        assert parameters.env["POSTGRES_USER"] == "reminder_worker"
        assert "BOT_TOKEN" not in parameters.env
        assert "LLM_API_KEY" not in parameters.env
        async with stdio_client(parameters) as (read, write):
            async with ClientSession(read, write, read_timeout_seconds=8) as session:
                await session.initialize()
                direct = await session.call_tool("add_reminder", query.model_dump())
                assert direct.is_error
                assert direct.structured_content["code"] == "confirmation_denied"
        assert await pool.fetchval("SELECT count(*) FROM reminders") == 0
        client = ReminderMCPClient(parameters)
        assert (await client.consume(grant, access=REMINDER_CONFIRMATION)).created
        assert not (await client.consume(grant, access=REMINDER_CONFIRMATION)).created


async def test_expiry_after_authorization_and_future_boundary(database):
    settings, *_ = database
    async with await create_pool(settings) as pool:
        await Repository(pool, settings).initialize()
        actions = ReminderActions(pool, settings.bot_token)
        now = await pool.fetchval("SELECT clock_timestamp()")
        with pytest.raises(ToolDataError) as past:
            await actions.prepare(BOT, 1, OWNER, "проверка", now.isoformat())
        assert past.value.code == "reminder_past"
        assert await pool.fetchval("SELECT count(*) FROM pending_reminders") == 0
        with pytest.raises(ToolDataError) as missing_zone:
            await actions.prepare(BOT, 1, OWNER, "проверка", future()[:-6])
        assert missing_zone.value.code == "timezone_required"
        proposal = await actions.prepare(BOT, 2, OWNER, "проверка", future())
        grant = await actions.decide(BOT, OWNER, proposal.id, confirm=True)
        await pool.execute(
            "UPDATE pending_reminders SET expires_at = clock_timestamp() WHERE id = $1", proposal.id
        )
        with pytest.raises(ToolDataError) as expired:
            await ReminderWriter(pool).consume(grant.query, grant.metadata)
        assert expired.value.code == "confirmation_expired"
        assert await pool.fetchval("SELECT state FROM pending_reminders") == "expired"
        assert await pool.fetchval("SELECT proof_hash FROM pending_reminders") is None
        assert await pool.fetchval("SELECT count(*) FROM reminders") == 0
