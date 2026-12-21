"""Команды напоминания и callback владельца в личном чате."""

import logging
import time
from contextlib import suppress
from datetime import UTC, datetime
from uuid import UUID

import asyncpg
from aiogram import F, Router
from aiogram.exceptions import ClientDecodeError, TelegramAPIError
from aiogram.filters import Command, CommandObject
from aiogram.types import CallbackQuery, InlineKeyboardButton, InlineKeyboardMarkup, Message, Update

from app.access_policy import REMINDER_CONFIRMATION
from app.agent_audit import Decision, RequestOwner, save_decision
from app.reminder_client import ReminderMCPClient
from app.reminder_time import local_label, zone_for
from app.reminders import Proposal, ReminderActions
from app.replies import Reply, deliver_direct
from app.tool_contracts import ERROR_MESSAGES, ToolDataError

DB_ERRORS = (asyncpg.PostgresError, asyncpg.InterfaceError, OSError, TimeoutError)
logger = logging.getLogger(__name__)


def proposal_reply(proposal: Proposal) -> Reply:
    return Reply.text(
        f"Напоминание: {proposal.text}\n"
        f"Время: {local_label(proposal.remind_at, proposal.timezone)}",
        confirmation=proposal.id,
        markup=InlineKeyboardMarkup(
            inline_keyboard=[
                [
                    InlineKeyboardButton(
                        text="Подтвердить", callback_data=f"remind:yes:{proposal.id.hex}"
                    ),
                    InlineKeyboardButton(
                        text="Отменить", callback_data=f"remind:no:{proposal.id.hex}"
                    ),
                ]
            ]
        ),
    )


def create_reminder_router(
    actions: ReminderActions, writer: ReminderMCPClient, audit_pool: asyncpg.Pool | None = None
) -> Router:
    router = Router(name="reminders")
    router.message.middleware(deliver_direct)
    router.callback_query.middleware(deliver_direct)
    router.message.filter(F.chat.type == "private", F.from_user, ~F.from_user.is_bot)

    async def record(
        owner: RequestOwner, started: datetime, timer: float, decision: Decision
    ) -> None:
        if audit_pool is None:
            return
        try:
            await save_decision(
                audit_pool, owner, started, int((time.monotonic() - timer) * 1000), decision
            )
        except DB_ERRORS:
            logger.warning("reminder audit unavailable")

    @router.message(Command("timezone"))
    async def timezone_command(message: Message, command: CommandObject) -> Reply:
        name = (command.args or "").strip()
        cancelled = False
        try:
            if name:
                cancelled = await actions.set_timezone(message.from_user.id, name)
            else:
                name = await actions.timezone_for(message.from_user.id)
            reply = ERROR_MESSAGES["timezone_required"]
            if name:
                local_now = datetime.now(UTC).astimezone(zone_for(name))
                reply = f"Часовой пояс: {name}. Сейчас {local_now:%H:%M}."
                if cancelled:
                    reply += "\nПрежняя карточка отменена. Задайте напоминание заново."
        except ToolDataError as exc:
            reply = str(exc)
        except DB_ERRORS:
            reply = "Не удалось получить или сохранить часовой пояс. Попробуйте позже."
        return Reply.text(reply)

    @router.message(Command("remind"))
    async def remind(
        message: Message, command: CommandObject, event_update: Update
    ) -> Reply | None:
        started, timer = datetime.now(UTC), time.monotonic()
        owner = RequestOwner(message.bot.id, message.from_user.id, event_update.update_id)
        requested_at, separator, text = (command.args or "").partition("|")
        if not separator:
            await record(
                owner,
                started,
                timer,
                Decision(
                    "refused", verification="failed", outcome="rejected", reason="remind_format"
                ),
            )
            return Reply.text("Формат: /remind YYYY-MM-DDTHH:MM | текст напоминания")
        try:
            proposal = await actions.prepare(
                message.bot.id,
                event_update.update_id,
                message.from_user.id,
                text,
                requested_at.strip(),
            )
            if proposal.state != "pending":
                code = (
                    "confirmation_expired" if proposal.state == "expired" else "confirmation_denied"
                )
                raise ToolDataError(code)
        except ToolDataError as exc:
            await record(
                owner,
                started,
                timer,
                Decision(
                    "clarify",
                    ("add_reminder",),
                    verification="failed",
                    outcome="clarify",
                    reason=exc.code,
                ),
            )
            return Reply.text(str(exc))
        except DB_ERRORS:
            return Reply.text("Не удалось подготовить напоминание. Попробуйте позже.")

        await record(
            owner,
            started,
            timer,
            Decision(
                "prepare",
                ("add_reminder",),
                proposal.remind_at.isoformat(),
                "passed",
                "pending",
                "confirmation",
            ),
        )
        return proposal_reply(proposal)

    @router.callback_query(F.data.startswith("remind:"))
    async def reminder_callback(
        callback: CallbackQuery, event_update: Update, work=None
    ) -> Reply | None:
        message = callback.message
        if (
            not isinstance(message, Message)
            or message.chat.type != "private"
            or message.chat.id != callback.from_user.id
        ):
            await callback.answer("Подтверждение доступно в личном чате.")
            return
        with suppress(TelegramAPIError, ClientDecodeError, OSError):
            await callback.answer()
        started, timer = datetime.now(UTC), time.monotonic()
        owner = RequestOwner(callback.bot.id, callback.from_user.id, event_update.update_id)
        invoked = ()
        verified = "failed"
        try:
            _, choice, raw_id = callback.data.split(":", 2)
            if choice not in {"yes", "no"} or len(raw_id) != 32:
                raise ValueError
            action_id = UUID(hex=raw_id)
        except (ValueError, AttributeError):
            return Reply.text(ERROR_MESSAGES["confirmation_denied"])
        try:
            grant = await actions.decide(
                callback.bot.id, callback.from_user.id, action_id, confirm=choice == "yes"
            )
            if grant is None:
                reply = "Напоминание отменено."
                decision = Decision("confirm", verification="passed", reason="cancelled")
            else:
                invoked = ("add_reminder",)
                verified = "passed"
                result = await writer.consume(grant, access=REMINDER_CONFIRMATION)
                reply = (
                    f"Напоминание {'сохранено' if result.created else 'уже сохранено'}. "
                    f"ID: {result.reminder_id}\n"
                    f"Время: {local_label(result.remind_at, result.timezone)}"
                )
                decision = Decision(
                    "confirm", invoked, result.remind_at.isoformat(), verified, "ok", "confirmed"
                )
        except ToolDataError as exc:
            reply = str(exc)
            decision = Decision(
                "confirm", invoked, verification=verified, outcome="failed", reason=exc.code
            )
        except DB_ERRORS:
            reply = ERROR_MESSAGES["reminder_unavailable"]
            decision = Decision(
                "confirm",
                invoked,
                verification=verified,
                outcome="unavailable",
                reason="reminder_unavailable",
            )
        if invoked and work and work.health:
            work.health.mcp.record(
                "unavailable" if decision.reason == "reminder_unavailable" else "ok"
            )
        await record(owner, started, timer, decision)
        return Reply.text(reply)

    return router
