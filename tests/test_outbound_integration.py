import asyncio
import os
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from unittest.mock import AsyncMock
from uuid import uuid4

import pytest
from aiogram import Bot
from aiogram.exceptions import (
    TelegramForbiddenError,
    TelegramNetworkError,
    TelegramRetryAfter,
    TelegramServerError,
)
from aiogram.methods import SendMessage
from aiogram.types import Chat, Message
from test_integration import database as database

from app import migrate
from app.access_policy import REMINDER_CONFIRMATION
from app.db import create_pool
from app.delivery import NotificationDelivery
from app.notifications import Destination, Notifications
from app.outbound import LATE_WINDOW, LEASE_TIME, DeliveryResult, OutboundQueue
from app.reminder_client import ReminderMCPClient, reminder_server_parameters
from app.reminders import ReminderActions, ReminderWriter
from app.storage import Repository

BOT = 123456789
ACTOR = 41
CHAT = 9141
TEXT = "Проверить <текст> и ссылку https://example.invalid"
SECONDS = timedelta(seconds=1)
pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(
        os.environ.get("RUN_INTEGRATION") != "1", reason="Требуется PostgreSQL Docker"
    ),
]


@dataclass
class Clock:
    now: datetime

    def __call__(self) -> datetime:
        return self.now

    def advance(self, seconds: int) -> None:
        self.now += seconds * SECONDS


@pytest.fixture
def due():
    return (datetime.now(UTC) + timedelta(days=1)).replace(microsecond=0)


async def legacy_proposal(pool, due, update, text):
    """Populate only fields present in schema 7/8, before the current app starts."""
    await pool.execute(
        "INSERT INTO assistant_users (user_id) VALUES($1) ON CONFLICT DO NOTHING", ACTOR
    )
    return await pool.fetchval(
        """INSERT INTO pending_reminders
           (id,bot_id,update_id,owner_id,text,remind_at,timezone,expires_at)
           VALUES(gen_random_uuid(),$1,$2,$3,$4,$5,$6,clock_timestamp()+interval '5 minutes')
           RETURNING id""",
        BOT,
        update,
        ACTOR,
        text,
        due,
        getattr(due.tzinfo, "key", "UTC"),
    )


async def legacy_confirmation(pool, settings, due, *, real_mcp=False):
    key = await legacy_proposal(pool, due, 1, TEXT)
    actions = ReminderActions(pool, settings.bot_token)
    grant = await actions.decide(BOT, ACTOR, key, confirm=True)
    if real_mcp:
        writer = ReminderMCPClient(reminder_server_parameters(settings))
        return await writer.consume(grant, access=REMINDER_CONFIRMATION)
    return await ReminderWriter(pool).consume(grant.query, grant.metadata)


async def confirmation(pool, settings, due, *, bot=BOT, update=1, text=TEXT, real_mcp=False):
    actions = ReminderActions(pool, settings.bot_token)
    proposal = await actions.prepare(bot, update, ACTOR, text, due.isoformat())
    grant = await actions.decide(bot, ACTOR, proposal.id, confirm=True)
    if real_mcp:
        writer = ReminderMCPClient(reminder_server_parameters(settings))
        return await writer.consume(grant, access=REMINDER_CONFIRMATION)
    return await ReminderWriter(pool).consume(grant.query, grant.metadata)


async def observe(pool, *, bot=BOT, chat=CHAT, offset=0):
    await Notifications(pool, None).observe(
        Destination(bot, ACTOR, chat), datetime.now(UTC) + offset * SECONDS, offset + 1
    )


def sender(message_id=52):
    return AsyncMock(
        spec=Bot,
        **{
            "send_message.return_value": Message(
                message_id=message_id,
                date=datetime.now(UTC),
                chat=Chat(id=CHAT, type="private"),
            )
        },
    )


async def event(pool, receipt):
    return await pool.fetchrow(
        "SELECT * FROM outbound_events WHERE reminder_id=$1", receipt.reminder_id
    )


async def attempts(pool, receipt):
    return await pool.fetch(
        """
        SELECT a.* FROM outbound_attempts a JOIN outbound_events e ON a.event_id=e.id
        WHERE e.reminder_id=$1 ORDER BY a.number
        """,
        receipt.reminder_id,
    )


async def test_migration_from_v7_race_deduplicates_and_sends_only_to_known_destination(
    database, due, monkeypatch
):
    settings, *_ = database
    clock = Clock(due - SECONDS)
    async with await create_pool(settings) as first, await create_pool(settings) as second:
        steps = migrate._load_migrations()
        with monkeypatch.context() as patch:
            patch.setattr(migrate, "_load_migrations", lambda: steps[:7])
            await Repository(first, settings).initialize()
        receipt = await legacy_confirmation(first, settings, due, real_mcp=True)
        awaiting = ReminderActions(first, settings.bot_token)
        unfinished = await legacy_proposal(first, due, 2, "Без подтверждения")
        await awaiting.decide(BOT, ACTOR, unfinished, confirm=True)
        await Repository(first, settings).initialize()
        queue = OutboundQueue(first, BOT, clock=clock)
        concurrent = OutboundQueue(second, BOT, clock=clock)
        assert sorted(await asyncio.gather(queue.enqueue(), concurrent.enqueue())) == [0, 1]
        assert await queue.enqueue() == 0
        assert await first.fetchval("SELECT count(*) FROM outbound_events") == 1
        assert (await event(first, receipt))["status"] == "pending"
        assert await queue.claim(uuid4()) is None

        clock.advance(1)
        bot = sender()
        worker, other = NotificationDelivery(queue, bot), NotificationDelivery(concurrent, bot)
        assert await worker.tick() == 0
        assert (await event(first, receipt))["attempts"] == 0
        await observe(first, bot=BOT + 1, chat=1234)
        assert await worker.tick() == 0
        await observe(first)

        async def send_without_database_lock(**kwargs):
            async with second.acquire() as connection, connection.transaction():
                await connection.fetchval(
                    "SELECT true FROM outbound_events WHERE status='sending' FOR UPDATE NOWAIT"
                )
                await connection.fetchval(
                    """
                    SELECT true FROM notification_preferences WHERE bot_id=$1 FOR UPDATE NOWAIT
                    """,
                    BOT,
                )
            return Message(message_id=52, date=due, chat=Chat(id=CHAT, type="private"))

        bot.send_message.side_effect = send_without_database_lock
        assert sorted(await asyncio.gather(worker.tick(), other.tick())) == [0, 1]
        bot.send_message.assert_awaited_once()
        args = bot.send_message.call_args.kwargs
        assert args["chat_id"] == CHAT and args["parse_mode"] is None
        assert args["link_preview_options"].is_disabled
        assert TEXT in args["text"] and "опозданием" not in args["text"]
        row = await event(first, receipt)
        assert row["telegram_message_id"] == 52 and row["status"] == "sent"
        assert row["lease_token"] is None
        assert [(a["number"], a["outcome"]) for a in await attempts(first, receipt)] == [
            (1, "sent")
        ]
        assert await NotificationDelivery(concurrent, bot).tick() == 0


async def test_late_window_is_inclusive_and_each_due_reminder_gets_its_own_message(database, due):
    settings, *_ = database
    clock = Clock(due + LATE_WINDOW)
    async with await create_pool(settings) as pool:
        await Repository(pool, settings).initialize()
        await confirmation(pool, settings, due - SECONDS, update=1, text="Просрочено")
        edge = await confirmation(pool, settings, due, update=2, text="На границе")
        recent = await confirmation(pool, settings, due + SECONDS, update=3, text="Готово")
        future = await confirmation(pool, settings, clock.now + SECONDS, update=4, text="Будущее")
        await observe(pool)
        bot = sender()
        assert await NotificationDelivery(OutboundQueue(pool, BOT, clock=clock), bot).tick() == 2
        messages = [call.kwargs["text"] for call in bot.send_message.call_args_list]
        assert len(messages) == 2
        assert all("опозданием" in text for text in messages)
        assert "На границе" in messages[0] and "Готово" in messages[1]
        assert (
            await pool.fetchval("SELECT count(*) FROM outbound_events WHERE status='missed'") == 1
        )
        assert [(await event(pool, item))["status"] for item in (edge, recent, future)] == [
            "sent",
            "sent",
            "pending",
        ]


async def test_rate_limit_retry_and_three_attempt_ceiling(database, due, caplog):
    settings, *_ = database
    clock = Clock(due)
    async with await create_pool(settings) as pool:
        await Repository(pool, settings).initialize()
        receipt = await confirmation(pool, settings, due)
        await observe(pool)
        wire = SendMessage(chat_id=CHAT, text=TEXT)
        bot = sender()
        bot.send_message.side_effect = [
            TelegramRetryAfter(wire, "PRIVATE_RESPONSE", 40),
            TelegramServerError(wire, "PRIVATE_RESPONSE"),
            TelegramNetworkError(wire, "PRIVATE_RESPONSE"),
        ]
        worker = NotificationDelivery(OutboundQueue(pool, BOT, clock=clock), bot)
        assert await worker.tick() == 1
        assert (await event(pool, receipt))["next_attempt_at"] == due + 40 * SECONDS
        clock.advance(39)
        assert await worker.tick() == 0
        clock.advance(1)
        assert await worker.tick() == 1
        row = await event(pool, receipt)
        assert row["status"] == "retry_wait" and row["next_attempt_at"] == due + 100 * SECONDS
        clock.advance(60)
        assert await worker.tick() == 1
        assert (await event(pool, receipt))["status"] == "failed"
        assert [(a["outcome"], a["error_code"]) for a in await attempts(pool, receipt)] == [
            ("retryable", "rate_limit"),
            ("retryable", "telegram_server"),
            ("unknown", "network_unknown"),
        ]
        clock.advance(100)
        assert await worker.tick() == 0 and bot.send_message.await_count == 3
        assert "PRIVATE_RESPONSE" not in caplog.text and TEXT not in caplog.text


async def test_permanent_failure_and_retry_past_deadline_are_terminal(database, due):
    settings, *_ = database
    clock = Clock(due + LATE_WINDOW - 14 * SECONDS)
    async with await create_pool(settings) as pool:
        await Repository(pool, settings).initialize()
        first = await confirmation(pool, settings, due, update=1)
        second = await confirmation(pool, settings, due + SECONDS, update=2)
        await observe(pool)
        wire = SendMessage(chat_id=CHAT, text=TEXT)
        bot = sender()
        bot.send_message.side_effect = [
            TimeoutError("PRIVATE_RESPONSE"),
            TelegramForbiddenError(wire, "PRIVATE_RESPONSE"),
        ]
        worker = NotificationDelivery(OutboundQueue(pool, BOT, clock=clock), bot)
        assert await worker.tick() == 2
        assert ((await event(pool, first))["status"], (await event(pool, second))["status"]) == (
            "missed",
            "failed",
        )
        assert (await attempts(pool, first))[0]["outcome"] == "unknown"
        assert (await attempts(pool, second))[0]["outcome"] == "permanent"
        clock.advance(30)
        assert await worker.tick() == 0


async def test_restart_recovers_unknown_send_and_fences_old_result(database, due):
    settings, *_ = database
    clock = Clock(due)
    async with await create_pool(settings) as first:
        await Repository(first, settings).initialize()
        receipt = await confirmation(first, settings, due)
        await observe(first)
        queue = OutboundQueue(first, BOT, clock=clock)
        assert await queue.enqueue() == 1
        lost = await queue.claim(uuid4())
        assert await queue.authorize(lost) is not None
        assert await queue.authorize(lost) is None
        assert await queue.recover() == 0

    clock.now += LEASE_TIME
    async with await create_pool(settings) as second:
        queue = OutboundQueue(second, BOT, clock=clock)
        concurrent = OutboundQueue(second, BOT, clock=clock)
        assert not await queue.finish(lost, DeliveryResult("sent", message_id=999))
        assert sorted(await asyncio.gather(queue.recover(), concurrent.recover())) == [0, 1]
        transient = (await attempts(second, receipt))[0]
        assert transient["outcome"] == "unknown" and transient["error_code"] == "lease_expired"
        assert await queue.claim(uuid4()) is None
        clock.advance(15)
        current = await queue.claim(uuid4())
        assert (
            current.event_id == lost.event_id
            and current.token != lost.token
            and current.number == 2
        )
        dispatch = await queue.authorize(current)
        assert dispatch.late
        assert not await queue.finish(lost, DeliveryResult("sent", message_id=999))
        assert await queue.finish(current, DeliveryResult("sent", message_id=64))
        assert not await queue.finish(current, DeliveryResult("sent", message_id=65))
        assert (await event(second, receipt))["telegram_message_id"] == 64


async def test_preflight_rechecks_address_confirmation_and_deadline(database, due):
    settings, *_ = database
    clock = Clock(due)
    async with await create_pool(settings) as pool:
        await Repository(pool, settings).initialize()
        updated = await confirmation(pool, settings, due, update=1)
        withdrawn = await confirmation(pool, settings, due + SECONDS, update=2)
        overdue = await confirmation(pool, settings, due + 2 * SECONDS, update=3)
        await observe(pool)
        queue = OutboundQueue(pool, BOT, clock=clock)
        assert await queue.enqueue() == 3
        lease = await queue.claim(uuid4())
        await observe(pool, chat=9242, offset=2)
        assert (await queue.authorize(lease)).chat_id == 9242
        assert await queue.finish(lease, DeliveryResult("sent", message_id=40))
        assert (await event(pool, updated))["status"] == "sent"

        clock.advance(1)
        lease = await queue.claim(uuid4())
        await pool.execute(
            """
            UPDATE pending_reminders p SET state='confirmed' FROM reminders r
            WHERE p.id=r.action_id AND r.id=$1
            """,
            withdrawn.reminder_id,
        )
        assert await queue.authorize(lease) is None
        assert (await event(pool, withdrawn))["status"] == "cancelled"
        assert (await attempts(pool, withdrawn))[0]["send_started_at"] is None

        clock.now = due + 2 * SECONDS + LATE_WINDOW
        lease = await queue.claim(uuid4())
        clock.advance(1)
        assert await queue.authorize(lease) is None
        assert (await event(pool, overdue))["status"] == "missed"
        assert (await attempts(pool, overdue))[0]["send_started_at"] is None


async def test_claim_that_never_reached_telegram_recovers_as_skipped(database, due):
    settings, *_ = database
    clock = Clock(due)
    async with await create_pool(settings) as pool:
        await Repository(pool, settings).initialize()
        receipt = await confirmation(pool, settings, due)
        await observe(pool)
        queue = OutboundQueue(pool, BOT, clock=clock)
        await queue.enqueue()
        previous = await queue.claim(uuid4())
        assert not await queue.finish(previous, DeliveryResult("sent", message_id=1))
        clock.now += LEASE_TIME
        assert await queue.authorize(previous) is None
        assert await queue.recover() == 1
        first = (await attempts(pool, receipt))[0]
        assert first["outcome"] == "skipped" and first["send_started_at"] is None
        assert await queue.claim(uuid4()) is None
        clock.advance(15)
        current = await queue.claim(uuid4())
        assert current.number == 2 and current.token != previous.token
