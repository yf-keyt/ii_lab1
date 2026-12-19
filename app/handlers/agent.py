"""Представление каталога, аудита и выбора населённого пункта в Telegram."""

from datetime import UTC
from uuid import UUID

from aiogram import F, Router
from aiogram.filters import Command
from aiogram.types import CallbackQuery, InlineKeyboardButton, InlineKeyboardMarkup, Message, Update

from app.agent import Agent
from app.agent_audit import RequestOwner, last_decision
from app.agent_mcp import AGENT_TOOLS
from app.agent_reply import AgentReply
from app.formatting import render_answer
from app.handlers.reminders import DB_ERRORS, show_proposal
from app.mcp_client import DiscoveryError
from app.reminder_time import zone_for
from app.specialists import MATERIALS_NOT_FOUND, SELECTABLE_LOCATIONS
from app.storage import BusyError, Repository
from app.tool_contracts import ERROR_MESSAGES, ToolDataError

ACTIONS = {
    "respond": "ответ без инструмента",
    "clarify": "уточнение",
    "read": "чтение через инструмент",
    "prepare": "подготовка напоминания",
    "confirm": "обработка подтверждения напоминания",
    "refused": "запрос отклонён",
}
VERIFICATION = {"passed": "пройдена", "failed": "не пройдена", "not_required": "не требовалась"}
OUTCOMES = {
    "ok": "успешно",
    "pending": "ожидает подтверждения",
    "clarify": "требуется уточнение",
    "failed": "ошибка",
    "unavailable": "сервис недоступен",
    "rejected": "отклонено",
}
REASONS = {
    "schedule_dates": "даты расписания не согласованы с запросом",
    "ungrounded": "нет подтверждённого результата",
    "dismissed": "уточнение отменено",
    "ordinary": "инструмент не требовался",
    "mode": "активен режим перевода или ревью",
    "missing": "недостаточно данных для действия",
    "facts": "запрошены актуальные данные",
    "confirmation": "для записи нужно подтверждение владельца",
    "ambiguous_city": "найдено несколько совпадений",
    "limit": "превышен лимит двух MCP-вызовов",
    "mixed": "напоминание подтверждается отдельно",
    "long": "превышен предел контекста",
    "confirmed": "владелец подтвердил запись",
    "cancelled": "владелец отменил подготовку",
    MATERIALS_NOT_FOUND: "подходящие материалы не найдены",
}


async def show_reply(message: Message, reply: AgentReply) -> None:
    if reply.proposal is not None:
        await show_proposal(message, reply.proposal)
        return
    markup = None
    if reply.selection is not None:
        markup = InlineKeyboardMarkup(
            inline_keyboard=[
                [
                    InlineKeyboardButton(
                        text=f"{index}. {label[:58]}",
                        callback_data=f"weather:{reply.selection.id.hex}:{index}",
                    )
                ]
                for index, label in enumerate(reply.selection.labels, 1)
            ]
        )
    parts = render_answer(reply.text, markdown=reply.markdown)
    for index, part in enumerate(parts):
        await message.answer(
            part.text,
            entities=part.entities,
            parse_mode=None,
            reply_markup=markup if index == len(parts) - 1 else None,
        )
    if reply.truncated:
        await message.answer("Ответ достиг лимита генерации. Можно попросить продолжить.")


def create_agent_router(repository: Repository, agent: Agent) -> Router:
    router = Router(name="agent-commands")
    router.message.filter(F.chat.type == "private", F.from_user, ~F.from_user.is_bot)

    @router.message(Command("tools"))
    async def tools(message: Message) -> None:
        try:
            catalog = await agent.mcp.catalog()
        except DiscoveryError:
            await message.answer(ERROR_MESSAGES["mcp_unavailable"], parse_mode=None)
            return
        lines = []
        for tool in catalog.tools:
            if tool.name not in AGENT_TOOLS:
                continue
            kind = "изменение, нужно подтверждение" if tool.name == "add_reminder" else "чтение"
            description = " ".join((tool.description or "описание отсутствует").split())[:240]
            lines.append(f"• {tool.name} — {description} ({kind})")
        answer = (
            "\n".join(["Доступные инструменты:", *lines])
            if lines
            else (ERROR_MESSAGES["mcp_unavailable"])
        )
        await message.answer(answer, parse_mode=None)

    @router.message(Command("why"))
    async def why(message: Message) -> None:
        try:
            row = await last_decision(repository.pool, message.bot.id, message.from_user.id)
            if row is None:
                await message.answer("Решений по вашим запросам пока нет.")
                return
            zone = zone_for(row["timezone"]) if row["timezone"] else UTC
            shown = row["observed_at"].astimezone(zone)
        except (ToolDataError, *DB_ERRORS):
            await message.answer("Не удалось прочитать последнее решение. Попробуйте позже.")
            return
        reason = REASONS.get(row["reason"], ERROR_MESSAGES.get(row["reason"], "ошибка обработки"))
        tool_names = ", ".join(row["tools"]) or "—"
        await message.answer(
            f"Последний запрос: {shown:%d.%m.%Y %H:%M} ({row['timezone'] or 'UTC'})\n"
            f"Действие: {ACTIONS[row['action']]}\nИнструменты: {tool_names}\n"
            f"Аргументы: {row['arguments'] or '—'}\nПроверка: {VERIFICATION[row['verification']]}\n"
            f"Выполнение: {OUTCOMES[row['outcome']]}\nПричина: {reason}",
            parse_mode=None,
        )

    @router.callback_query(F.data.startswith("weather:"))
    async def select_weather(callback: CallbackQuery, event_update: Update) -> None:
        message = callback.message
        if (
            not isinstance(message, Message)
            or message.chat.type != "private"
            or callback.from_user.id != message.chat.id
        ):
            await callback.answer("Выбор доступен в личном чате.")
            return
        await callback.answer()
        try:
            _, raw, number = callback.data.split(":", 2)
            if len(raw) != 32 or not number.isascii() or not number.isdecimal():
                raise ValueError
            identifier, choice = UUID(hex=raw), int(number)
            if not 1 <= choice <= SELECTABLE_LOCATIONS:
                raise ValueError
        except (ValueError, AttributeError):
            await message.answer("Выбор недоступен. Запросите погоду снова.")
            return
        owner = RequestOwner(callback.bot.id, callback.from_user.id, event_update.update_id)
        try:
            async with repository.session(owner.user) as session:
                reply = await agent.select_weather(session, owner, identifier, choice)
        except (BusyError, *DB_ERRORS):
            await message.answer("Не удалось обработать выбор. Попробуйте позже.")
            return
        if reply is None:
            await message.answer("Выбор недоступен. Запросите погоду снова.")
        else:
            await show_reply(message, reply)

    return router
