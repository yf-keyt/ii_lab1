"""Команды напоминания и callback владельца в личном чате."""

from datetime import UTC, datetime
from uuid import UUID

import asyncpg
from aiogram import F, Router
from aiogram.filters import Command, CommandObject
from aiogram.types import CallbackQuery, InlineKeyboardButton, InlineKeyboardMarkup, Message, Update

from app.reminder_client import ReminderMCPClient
from app.reminder_time import local_label, zone_for
from app.reminders import ReminderActions
from app.tool_contracts import ERROR_MESSAGES, ToolDataError

DB_ERRORS = (asyncpg.PostgresError, asyncpg.InterfaceError, OSError, TimeoutError)


def create_reminder_router(actions: ReminderActions, writer: ReminderMCPClient) -> Router:
    router = Router(name="reminders")
    router.message.filter(F.chat.type == "private", F.from_user, ~F.from_user.is_bot)

    @router.message(Command("timezone"))
    async def timezone_command(message: Message, command: CommandObject) -> None:
        name = (command.args or "").strip()
        try:
            if name:
                await actions.set_timezone(message.from_user.id, name)
            else:
                name = await actions.timezone_for(message.from_user.id)
            reply = ERROR_MESSAGES["timezone_required"]
            if name:
                local_now = datetime.now(UTC).astimezone(zone_for(name))
                reply = f"Часовой пояс: {name}. Сейчас {local_now:%H:%M}."
        except ToolDataError as exc:
            reply = str(exc)
        except DB_ERRORS:
            reply = "Не удалось получить или сохранить часовой пояс. Попробуйте позже."
        await message.answer(reply, parse_mode=None)

    @router.message(Command("remind"))
    async def remind(message: Message, command: CommandObject, event_update: Update) -> None:
        requested_at, separator, text = (command.args or "").partition("|")
        if not separator:
            await message.answer(
                "Формат: /remind YYYY-MM-DDTHH:MM | текст напоминания", parse_mode=None
            )
            return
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
            await message.answer(str(exc), parse_mode=None)
            return
        except DB_ERRORS:
            await message.answer("Не удалось подготовить напоминание. Попробуйте позже.")
            return

        await message.answer(
            f"Напоминание: {proposal.text}\n"
            f"Время: {local_label(proposal.remind_at, proposal.timezone)}",
            parse_mode=None,
            reply_markup=InlineKeyboardMarkup(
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

    @router.callback_query(F.data.startswith("remind:"))
    async def reminder_callback(callback: CallbackQuery) -> None:
        message = callback.message
        if (
            not isinstance(message, Message)
            or message.chat.type != "private"
            or message.chat.id != callback.from_user.id
        ):
            await callback.answer("Подтверждение доступно в личном чате.")
            return
        await callback.answer()
        try:
            _, choice, raw_id = callback.data.split(":", 2)
            if choice not in {"yes", "no"} or len(raw_id) != 32:
                raise ValueError
            action_id = UUID(hex=raw_id)
        except (ValueError, AttributeError):
            await message.answer(ERROR_MESSAGES["confirmation_denied"])
            return
        try:
            grant = await actions.decide(
                callback.bot.id, callback.from_user.id, action_id, confirm=choice == "yes"
            )
            if grant is None:
                reply = "Напоминание отменено."
            else:
                result = await writer.consume(grant)
                reply = (
                    f"Напоминание {'сохранено' if result.created else 'уже сохранено'}. "
                    f"ID: {result.reminder_id}\n"
                    f"Время: {local_label(result.remind_at, result.timezone)}"
                )
        except ToolDataError as exc:
            reply = str(exc)
        except DB_ERRORS:
            reply = ERROR_MESSAGES["reminder_unavailable"]
        await message.answer(reply, parse_mode=None)

    return router
