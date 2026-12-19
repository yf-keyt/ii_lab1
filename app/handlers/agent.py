"""Представление каталога, аудита и выбора населённого пункта в Telegram."""

from contextlib import nullcontext, suppress
from datetime import UTC
from uuid import UUID

from aiogram import F, Router
from aiogram.exceptions import ClientDecodeError, TelegramAPIError
from aiogram.filters import Command
from aiogram.types import CallbackQuery, InlineKeyboardButton, InlineKeyboardMarkup, Message, Update

from app.agent import Agent
from app.agent_audit import RequestOwner, last_decision
from app.agent_mcp import AGENT_TOOLS
from app.agent_reply import AgentReply
from app.handlers.reminders import DB_ERRORS, proposal_reply
from app.mcp_client import DiscoveryError
from app.reminder_time import zone_for
from app.replies import Reply, deliver_direct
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
    "llm_quota": "исчерпан лимит запросов к модели",
    "llm_timeout": "модель не ответила вовремя",
    "llm_unavailable": "сервис модели недоступен",
    "llm_invalid": "ответ модели не прошёл проверку",
    "remind_format": "неверный формат /remind",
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


def format_reply(reply: AgentReply) -> Reply:
    if reply.proposal is not None:
        return proposal_reply(reply.proposal)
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
    return Reply.text(
        reply.text,
        source=reply.source,
        language=reply.language,
        markdown=reply.markdown,
        truncated=reply.truncated,
        markup=markup,
        weather_choice=reply.selection.id if reply.selection else None,
        clarification=reply.clarification,
    )


def create_agent_router(repository: Repository, agent: Agent) -> Router:
    router = Router(name="agent-commands")
    router.message.middleware(deliver_direct)
    router.callback_query.middleware(deliver_direct)
    router.message.filter(F.chat.type == "private", F.from_user, ~F.from_user.is_bot)

    @router.message(Command("tools"))
    async def tools(message: Message) -> Reply:
        try:
            catalog = await agent.mcp.catalog()
        except DiscoveryError:
            return Reply.text(ERROR_MESSAGES["mcp_unavailable"])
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
        return Reply.text(answer)

    @router.message(Command("why"))
    async def why(message: Message) -> Reply:
        try:
            row = await last_decision(repository.pool, message.bot.id, message.from_user.id)
            if row is None:
                return Reply.text("Решений по вашим запросам пока нет.")
            zone = zone_for(row["timezone"]) if row["timezone"] else UTC
            shown = row["observed_at"].astimezone(zone)
        except (ToolDataError, *DB_ERRORS):
            return Reply.text("Не удалось прочитать последнее решение. Попробуйте позже.")
        reason = REASONS.get(row["reason"], ERROR_MESSAGES.get(row["reason"], "ошибка обработки"))
        delivered = {
            "pending": "ожидается",
            "sent": "доставлено",
            "failed": "не подтверждена. Для повторной отправки используйте /retry",
            "interrupted": "обработка прервалась",
        }.get(row["delivery"], "нет данных")
        outcome = OUTCOMES[row["outcome"]]
        if row["action"] == "prepare":
            outcome = "предложение создано. Сейчас " + {
                "pending": "ожидает подтверждения",
                "expired": "срок истёк",
                "cancelled": "отменено",
                "completed": "сохранено",
                "confirmed": "подтверждено",
            }.get(row["card"], "статус неизвестен")
        if row["reason"] in {"matched_city", "ambiguous_city"}:
            outcome += ". " + ("Выбор города доступен" if row["choices"] else "Выбор города закрыт")
        tool_names = ", ".join(row["tools"]) or "—"
        return Reply.text(
            f"Последний запрос: {shown:%d.%m.%Y %H:%M} ({row['timezone'] or 'UTC'})\n"
            f"Действие: {ACTIONS[row['action']]}\nИнструменты: {tool_names}\n"
            f"Аргументы: {row['arguments'] or '—'}\nПроверка: {VERIFICATION[row['verification']]}\n"
            f"Выполнение: {outcome}\nПричина: {reason}\nДоставка: {delivered}",
        )

    @router.callback_query(F.data.startswith("weather:"))
    async def select_weather(
        callback: CallbackQuery, event_update: Update, work=None
    ) -> Reply | None:
        message = callback.message
        if (
            not isinstance(message, Message)
            or message.chat.type != "private"
            or callback.from_user.id != message.chat.id
        ):
            await callback.answer("Выбор доступен в личном чате.")
            return
        with suppress(TelegramAPIError, ClientDecodeError, OSError):
            await callback.answer()
        try:
            _, raw, number = callback.data.split(":", 2)
            if len(raw) != 32 or not number.isascii() or not number.isdecimal():
                raise ValueError
            identifier, choice = UUID(hex=raw), int(number)
            if not 1 <= choice <= SELECTABLE_LOCATIONS:
                raise ValueError
        except (ValueError, AttributeError):
            return Reply.text("Выбор недоступен. Запросите погоду снова.")
        owner = RequestOwner(callback.bot.id, callback.from_user.id, event_update.update_id)
        try:
            async with (
                nullcontext(work.session) if work else repository.session(owner.user)
            ) as session:
                reply = await agent.select_weather(session, owner, identifier, choice)
        except (BusyError, *DB_ERRORS):
            return Reply.text("Не удалось обработать выбор. Попробуйте позже.")
        if reply is None:
            return Reply.text("Выбор недоступен. Запросите погоду снова.")
        else:
            return format_reply(reply)

    return router
