"""Фоновый исполнитель доставки подтверждённых напоминаний."""

import asyncio
import logging
import time
from uuid import uuid4

import asyncpg
from aiogram import Bot
from aiogram.exceptions import (
    ClientDecodeError,
    TelegramAPIError,
    TelegramNetworkError,
    TelegramRetryAfter,
    TelegramServerError,
)
from aiogram.types import LinkPreviewOptions, Message

from app.briefing import DailyBriefing
from app.outbound import SEND_TIMEOUT, DeliveryResult, Dispatch, OutboundQueue
from app.reminder_time import local_label
from app.tool_contracts import ToolDataError

logger = logging.getLogger(__name__)
POLL_INTERVAL = 2
SEND_BATCH = 16
STOP_TIMEOUT = 15
DB_ERRORS = (asyncpg.PostgresError, asyncpg.InterfaceError, OSError, TimeoutError)


class NotificationDelivery:
    def __init__(self, queue: OutboundQueue, bot: Bot, briefing: DailyBriefing | None = None):
        self.queue = queue
        self.bot = bot
        self.briefing = briefing
        self.owner = uuid4()
        self.stopped = asyncio.Event()

    def stop(self) -> None:
        self.stopped.set()

    async def run(self) -> None:
        while not self.stopped.is_set():
            try:
                if await self.tick() == SEND_BATCH:
                    continue
            except DB_ERRORS:
                logger.warning("outbound_database_unavailable")
            try:
                async with asyncio.timeout(POLL_INTERVAL):
                    await self.stopped.wait()
            except TimeoutError:
                continue

    async def tick(self) -> int:
        await self.queue.enqueue()
        if self.briefing is not None:
            await self.queue.enqueue_briefings()
            await self.queue.cancel_stale_briefings()
        await self.queue.recover()
        processed = 0
        for _ in range(SEND_BATCH):
            if self.stopped.is_set():
                break
            lease = await self.queue.claim(self.owner)
            if lease is None:
                break
            processed += 1
            briefing_text = None
            if lease.kind == "briefing":
                seed = await self.queue.prepare_briefing(lease)
                if seed is None or self.briefing is None:
                    continue
                briefing_text = await self.briefing.build(seed)
            began = time.monotonic()
            dispatch = (
                await self.queue.authorize_briefing(lease, briefing_text)
                if briefing_text is not None
                else await self.queue.authorize(lease)
            )
            if dispatch is None:
                continue
            if time.monotonic() - began >= dispatch.lease_budget_seconds:
                result = DeliveryResult("skipped", "lease_expired")
            else:
                result = await self._send(dispatch)
            if not await self.queue.finish(lease, result):
                logger.warning(
                    "outbound_lease_lost event=%s attempt=%s", lease.event_id, lease.number
                )
                continue
            logger.info(
                "outbound_attempt event=%s attempt=%s outcome=%s code=%s",
                lease.event_id,
                lease.number,
                result.outcome,
                result.code,
            )
        return processed

    async def _send(self, dispatch: Dispatch) -> DeliveryResult:
        text = dispatch.text
        if dispatch.kind == "reminder":
            try:
                local = local_label(dispatch.due_at, dispatch.timezone)
            except (ToolDataError, ValueError, OverflowError):
                return DeliveryResult("permanent", "invalid_reminder")
            heading = "Напоминание с опозданием" if dispatch.late else "Напоминание"
            text = f"{heading}\n{text}\nЗапланировано: {local}"
        try:
            async with asyncio.timeout(SEND_TIMEOUT):
                message = await self.bot.send_message(
                    chat_id=dispatch.chat_id,
                    text=text,
                    parse_mode=None,
                    link_preview_options=LinkPreviewOptions(is_disabled=True),
                    request_timeout=SEND_TIMEOUT,
                )
        except TelegramRetryAfter as exc:
            return DeliveryResult("retryable", "rate_limit", retry_after=exc.retry_after)
        except TelegramServerError:
            return DeliveryResult("retryable", "telegram_server")
        except (TelegramNetworkError, OSError) as exc:
            code = "timeout_unknown" if isinstance(exc, TimeoutError) else "network_unknown"
            return DeliveryResult("unknown", code)
        except ClientDecodeError:
            return DeliveryResult("unknown", "reply_unknown")
        except TelegramAPIError:
            return DeliveryResult("permanent", "telegram_rejected")
        if (
            not isinstance(message, Message)
            or message.chat.id != dispatch.chat_id
            or message.message_id <= 0
        ):
            return DeliveryResult("unknown", "reply_unknown")
        return DeliveryResult("sent", message_id=message.message_id)
