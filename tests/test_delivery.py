import asyncio
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from unittest.mock import AsyncMock
from uuid import uuid4

import asyncpg
import pytest
from aiogram import Bot
from aiogram.exceptions import ClientDecodeError, TelegramMigrateToChat
from aiogram.methods import SendMessage
from aiogram.types import Chat, Message

from app import delivery
from app.delivery import NotificationDelivery
from app.outbound import DeliveryResult, Dispatch, Lease, OutboundQueue, next_state

NOW = datetime(2026, 12, 13, 9, 0, tzinfo=UTC)
CHAT = 7241


@pytest.mark.parametrize(
    "answer,outcome,code",
    [
        (None, "unknown", "reply_unknown"),
        (
            Message(message_id=8, date=NOW, chat=Chat(id=999, type="private")),
            "unknown",
            "reply_unknown",
        ),
        (
            TelegramMigrateToChat(SendMessage(chat_id=CHAT, text="plain"), "private", -774),
            "permanent",
            "telegram_rejected",
        ),
        (
            ClientDecodeError("private", ValueError("private"), "private"),
            "unknown",
            "reply_unknown",
        ),
    ],
)
async def test_malformed_acknowledgment_or_chat_migration_cannot_change_target(
    answer, outcome, code
):
    bot = AsyncMock(spec=Bot, **{"send_message.side_effect": [answer]})
    worker = NotificationDelivery(AsyncMock(spec=OutboundQueue), bot)
    result = await worker._send(Dispatch(CHAT, "plain", "UTC", NOW, False, 22))
    assert (result.outcome, result.code) == (outcome, code)
    bot.send_message.assert_awaited_once()
    assert bot.send_message.call_args.kwargs["chat_id"] == CHAT


async def test_invalid_stored_timezone_returns_permanent_outcome_before_http():
    bot = AsyncMock(spec=Bot)
    worker = NotificationDelivery(AsyncMock(spec=OutboundQueue), bot)
    outcome = await worker._send(Dispatch(CHAT, "plain", "UTC+90:00", NOW, False, 22))
    assert outcome == DeliveryResult("permanent", "invalid_reminder")
    bot.send_message.assert_not_awaited()


async def test_exhausted_lease_budget_skips_network(monkeypatch):
    queue = AsyncMock(spec=OutboundQueue)
    lease = Lease(uuid4(), uuid4(), uuid4(), 1)
    queue.claim.side_effect = [lease, None]
    queue.authorize.return_value = Dispatch(CHAT, "plain", "UTC", NOW, False, 1)
    clock = iter([1.0, 3.0])
    monkeypatch.setattr(delivery, "time", SimpleNamespace(monotonic=lambda: next(clock)))
    bot = AsyncMock(spec=Bot)
    worker = NotificationDelivery(queue, bot)
    assert await worker.tick() == 1
    queue.finish.assert_awaited_once_with(lease, DeliveryResult("skipped", "lease_expired"))
    bot.send_message.assert_not_awaited()


async def test_worker_retries_database_error_and_stops_cleanly(caplog, monkeypatch):
    queue = AsyncMock(spec=OutboundQueue)
    queue.enqueue.side_effect = [asyncpg.PostgresError("PRIVATE_DB_ERROR"), 0]
    monkeypatch.setattr(delivery, "POLL_INTERVAL", 0.001)
    worker = NotificationDelivery(queue, AsyncMock(spec=Bot))

    async def stop(_owner):
        worker.stop()
        return None

    queue.claim.side_effect = stop
    async with asyncio.timeout(1):
        await worker.run()
    assert queue.enqueue.await_count == 2
    assert "outbound_database_unavailable" in caplog.text
    assert "PRIVATE_DB_ERROR" not in caplog.text


def test_retry_exactly_at_deadline_is_allowed_and_huge_after_is_missed():
    row = {"next_attempt_at": NOW, "attempts": 2, "deadline_at": NOW + timedelta(seconds=60)}
    assert next_state(row, NOW, DeliveryResult("retryable", "rate_limit", retry_after=60)) == (
        "retry_wait",
        row["deadline_at"],
        "rate_limit",
    )
    assert next_state(row, NOW, DeliveryResult("retryable", "rate_limit", retry_after=10**100))[
        0
    ] == ("missed")
