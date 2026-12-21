"""Reminder calendar and zone checks through Telegram, PostgreSQL and MCP."""

import asyncio
import os
from datetime import datetime
from unittest.mock import AsyncMock

import pytest
from test_integration import database as database
from test_lab3_security import calls, route
from test_proactive_integration import Telegram

from app.access_policy import REMINDER_CONFIRMATION
from app.agent import Agent
from app.agent_mcp import MCPTools
from app.db import create_pool
from app.dialogue import Dialogue
from app.handlers.assistant import create_router
from app.handlers.reminders import create_reminder_router
from app.llm import LLMClient
from app.mcp_client import Catalog
from app.mcp_server import TOOLS
from app.reminder_client import ReminderMCPClient, reminder_server_parameters
from app.reminders import ReminderActions, ReminderWriter
from app.storage import Repository
from app.supervisor import Router, Supervisor
from app.tool_contracts import ToolDataError

pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(os.environ.get("RUN_INTEGRATION") != "1", reason="PostgreSQL Docker"),
]

BEFORE = datetime.fromisoformat("2090-10-12T23:59:00+03:00")
AFTER = datetime.fromisoformat("2090-10-13T00:01:00+03:00")


def bot_for(pool, settings):
    client = AsyncMock(spec=LLMClient)
    client.settings = settings
    mcp = AsyncMock(spec=MCPTools)
    mcp.catalog.return_value = Catalog(TOOLS, ())
    actions = ReminderActions(pool, settings.bot_token)
    agent = Agent(
        Dialogue(client, settings),
        mcp,
        actions,
        supervisor=Supervisor(Router(client)),
        clock=lambda: AFTER,
    )
    telegram = Telegram(settings.bot_token)
    writer = ReminderMCPClient(reminder_server_parameters(settings))
    telegram.dispatcher.include_router(create_reminder_router(actions, writer))
    telegram.dispatcher.include_router(
        create_router(Repository(pool, settings), agent.dialogue, agent)
    )
    return telegram, client


CONTINUE = {"action": "continue", "reference": "original"}
MISSING = {"kind": "missing_time"}
LOCAL = {"kind": "local", "local_time": "2090-10-13T18:00"}


def offer(client, when):
    client.complete_with_tools.side_effect = [
        route("schedule", "schedule"),
        calls("add_reminder", {"text": "отправить отчёт", "remind_at": when}),
    ]


async def test_relative_day_survives_queue_midnight_restart_and_repeated_clarification(database):
    settings, *_ = database
    async with await create_pool(settings) as pool:
        await Repository(pool, settings).initialize()
        tg, llm = bot_for(pool, settings)
        await tg.text("/timezone Europe/Moscow", chat=41)
        llm.structured_arguments.side_effect = [MISSING, CONTINUE, LOCAL]
        offer(llm, "2090-10-13T18:00")
        assert (
            "Во сколько"
            in (await tg.text("Напомни завтра отправить отчёт", chat=41, sent_at=BEFORE))[0]
        )
        ttl = await pool.fetchval("SELECT expires_at FROM agent_clarifications")
        # A wrong proposal must not move the original day or extend the five-minute TTL.
        offer(llm, "2090-10-14T18:00")
        response = await tg.send("в 18:00", chat=41, sent_at=AFTER)
        assert not response[0].reply_markup
        assert await pool.fetchval("SELECT count(*) FROM pending_reminders") == 0
        assert await pool.fetchval("SELECT expires_at FROM agent_clarifications") == ttl
        assert await pool.fetchval("SELECT reference_at FROM agent_clarifications") == BEFORE
        await tg.bot.session.close()
    async with await create_pool(settings) as pool:
        tg, llm = bot_for(pool, settings)
        tg.update_id = 100
        llm.structured_arguments.side_effect = [CONTINUE, LOCAL]
        offer(llm, "2090-10-13T18:00")
        message = (await tg.send("в 18:00", chat=41, sent_at=AFTER))[0]
        assert message.reply_markup and "2090-10-13 18:00" in message.text
        assert "2090-10-12T23:59" in llm.complete_with_tools.await_args.args[0][0]["content"]
        assert not await pool.fetchval("SELECT EXISTS(SELECT FROM agent_clarifications)")
        await tg.bot.session.close()


async def test_new_time_in_reply_uses_reply_clock_and_delayed_message_uses_send_date(database):
    settings, *_ = database
    async with await create_pool(settings) as pool:
        await Repository(pool, settings).initialize()
        tg, llm = bot_for(pool, settings)
        for who, inquiry, correction, proposed in [
            (41, "Напомни отправить отчёт", "завтра в 18:00", "2090-10-14T18:00"),
            (42, "Напомни завтра отправить отчёт", "через час", "2090-10-13T01:01"),
            (43, "Напомни завтра в 18:00 отправить отчёт", None, "2090-10-13T18:00"),
            (44, "Напомни через час отправить отчёт", None, "2090-10-13T00:59"),
        ]:
            await tg.text("/timezone Europe/Moscow", actor=who, chat=who)
            check = (
                {"kind": "duration", "elapsed_seconds": 3600}
                if who in (42, 44)
                else {"kind": "local", "local_time": proposed}
            )
            llm.structured_arguments.side_effect = (
                [MISSING, {"action": "continue", "reference": "current"}, check]
                if correction
                else [check]
            )
            offer(llm, proposed)
            msg = (await tg.send(inquiry, actor=who, chat=who, sent_at=BEFORE))[0]
            if correction:
                assert not msg.reply_markup
                offer(llm, proposed)
                msg = (await tg.send(correction, actor=who, chat=who, sent_at=AFTER))[0]
            assert msg.reply_markup and proposed.replace("T", " ") in msg.text, msg.text
        await tg.bot.session.close()


async def test_foreign_time_needs_clarification_and_corrected_local_time_is_accepted(database):
    settings, *_ = database
    async with await create_pool(settings) as pool:
        await Repository(pool, settings).initialize()
        tg, llm = bot_for(pool, settings)
        await tg.text("/timezone Asia/Yekaterinburg", chat=41)
        llm.structured_arguments.side_effect = [
            {"kind": "conflict"},
            CONTINUE,
            {"kind": "local", "local_time": "2090-10-14T20:00"},
        ]
        offer(llm, "2090-10-14T18:00+03:00")
        msg = (
            await tg.send(
                "Напомни завтра в 18:00 по Москве отправить отчёт", chat=41, sent_at=AFTER
            )
        )[0]
        assert not msg.reply_markup and "/timezone" in msg.text
        assert await pool.fetchval("SELECT count(*) FROM pending_reminders") == 0
        offer(llm, "2090-10-14T20:00")
        msg = (await tg.send("в 20:00", chat=41, sent_at=AFTER))[0]
        assert msg.reply_markup and "2090-10-14 20:00:00+05:00" in msg.text
        assert await pool.fetchval("SELECT count(*) FROM reminders") == 0
        await tg.bot.session.close()


async def test_timezone_change_revokes_buttons_and_keeps_confirmed_instant(database):
    settings, *_ = database
    async with await create_pool(settings) as pool:
        await Repository(pool, settings).initialize()
        tg, _ = bot_for(pool, settings)
        for who in (41, 42):
            await tg.text("/timezone Europe/Moscow", actor=who, chat=who)
            msg = (await tg.send("/remind 2090-10-13T18:00 | проверить", actor=who, chat=who))[0]
            if who == 41:
                button = msg.reply_markup.inline_keyboard[0][0].callback_data
        assert "отмен" not in (await tg.text("/timezone Europe/Moscow", chat=41))[0].lower()
        assert (
            await pool.fetchval("SELECT count(*) FROM pending_reminders WHERE state='pending'") == 2
        )
        assert "отмен" in (await tg.text("/timezone Asia/Yekaterinburg", chat=41))[0].lower()
        await tg.text("/timezone Europe/Moscow", chat=41)
        await tg.send(button, chat=41, callback=True)
        assert await pool.fetchval("SELECT count(*) FROM reminders") == 0
        assert (
            await pool.fetchval("SELECT state FROM pending_reminders WHERE owner_id=42")
            == "pending"
        )
        actions = ReminderActions(pool, settings.bot_token)
        card = await actions.prepare(tg.bot.id, 999, 41, "проверить", "2090-10-13T18:00")
        auth = await actions.decide(tg.bot.id, 41, card.id, confirm=True)
        await actions.set_timezone(41, "Asia/Yekaterinburg")
        writer = ReminderMCPClient(reminder_server_parameters(settings))
        saved = await writer.consume(auth, access=REMINDER_CONFIRMATION)
        assert saved.created and saved.remind_at == datetime.fromisoformat("2090-10-13T15:00Z")
        await actions.set_timezone(41, "UTC")
        assert not (await writer.consume(auth, access=REMINDER_CONFIRMATION)).created
        await tg.bot.session.close()


async def test_timezone_change_races_with_callback(database):
    settings, *_ = database
    async with await create_pool(settings) as pool:
        await Repository(pool, settings).initialize()
        actions = ReminderActions(pool, settings.bot_token)
        for user in range(41, 49):
            await actions.set_timezone(user, "Europe/Moscow")
            card = await actions.prepare(1, user, user, "отчёт", "2090-10-13T18:00")
            async with asyncio.timeout(5):
                changed, grant = await asyncio.gather(
                    actions.set_timezone(user, "UTC"),
                    actions.decide(1, user, card.id, confirm=True),
                    return_exceptions=True,
                )
            if isinstance(grant, ToolDataError):
                assert grant.code == "confirmation_denied" and changed is True
                with pytest.raises(ToolDataError, match="недоступно"):
                    await actions.decide(1, user, card.id, confirm=True)
            else:
                assert changed is False
                saved = await ReminderWriter(pool).consume(grant.query, grant.metadata)
                assert saved.created and saved.remind_at == card.remind_at
        assert not await pool.fetchval(
            "SELECT EXISTS(SELECT FROM pending_reminders WHERE state='pending')"
        )
