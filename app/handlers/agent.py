"""Представление каталога, аудита и выбора населённого пункта в Telegram."""

from contextlib import nullcontext, suppress
from datetime import UTC
from uuid import UUID

from aiogram import F, Router
from aiogram.exceptions import TelegramAPIError
from aiogram.filters import Command
from aiogram.types import (
    CallbackQuery,
    InlineKeyboardButton,
    InlineKeyboardMarkup,
    Message,
    MessageEntity,
    Update,
)

from app.agent import Agent, AgentReply
from app.agent_audit import RequestOwner, last_decision, weather_labels
from app.agent_mcp import AGENT_TOOLS
from app.city_choices import COPY_PREFIX, EXPIRED, PAGE_SIZE, WeatherSelection
from app.delivery import Reply, deliver_direct
from app.formatting import FormattedChunk, utf16_length
from app.handlers.reminders import DB_ERRORS, proposal_reply
from app.mcp_client import DiscoveryError
from app.reminder_time import zone_for
from app.storage import BusyError, Repository
from app.tool_contracts import ERROR_MESSAGES, ToolDataError
from app.weather import MAX_PLACES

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
    "matched_city": "точное совпадение с учётом населения",
    "choice_expired": "выбор города недоступен",
    "city_not_found": "город не найден",
    "llm_quota": "исчерпан лимит запросов к модели",
    "llm_timeout": "модель не ответила вовремя",
    "llm_unavailable": "модель недоступна",
    "llm_invalid": "некорректный ответ модели",
    "remind_format": "неверный формат /remind",
    "ordinary": "инструмент не требовался",
    "mode": "активен режим перевода или ревью",
    "missing": "недостаточно данных для действия",
    "ungrounded": "нет подтверждённого результата инструмента",
    "dismissed": "уточнение отменено",
    "facts": "запрошены актуальные данные",
    "confirmation": "для записи нужно подтверждение владельца",
    "ambiguous_city": "нужно выбрать город по совпадениям и данным о населении",
    "limit": "превышен лимит двух MCP-вызовов",
    "mixed": "напоминание подтверждается отдельно",
    "schedule_dates": "число выбранных дат не совпало с числом запросов расписания",
    "long": "превышен предел контекста",
    "confirmed": "владелец подтвердил запись",
    "cancelled": "владелец отменил подготовку",
}


def _choice_page(reply: Reply, selection: WeatherSelection, rows: list):
    start = selection.offset
    total = len(selection.labels)
    end = min(total, start + PAGE_SIZE)
    suffix = f", ещё {total - end}" if end < total else ""
    header = (
        f"Варианты {start + 1}–{end} из {total}{suffix}. "
        "Отправьте блок или нажмите кнопку. Срок выбора — 5 минут с первого ответа."
    )
    prefix = f"weather:{selection.id.hex}:"
    for i, label in enumerate(selection.labels[start:end], start + 1):
        block = COPY_PREFIX + label
        last = reply.parts[-1]
        intro = (header + "\n" if i == start + 1 else "") + f"{i}.\n"
        if utf16_length(last.text + "\n\n" + intro + block) > 4096 or len(last.entities) >= 100:
            reply.parts.append(FormattedChunk("", []))
            last = reply.parts[-1]
        before = last.text + ("\n\n" if last.text else "") + intro
        entity = MessageEntity(type="pre", offset=utf16_length(before), length=utf16_length(block))
        reply.parts[-1] = FormattedChunk(before + block, [*last.entities, entity])
        short = label if len(label) <= 58 else label[:25] + "…" + label[-32:]
        rows.append([InlineKeyboardButton(text=f"{i}. {short}", callback_data=prefix + str(i))])
    pages = []
    if start:
        pages.append(
            InlineKeyboardButton(text="← Назад", callback_data=prefix + f"p{start - PAGE_SIZE}")
        )
    if end < total:
        pages.append(
            InlineKeyboardButton(text=f"Ещё {total - end} →", callback_data=prefix + f"p{end}")
        )
    if pages:
        rows.append(pages)


def format_reply(reply: AgentReply) -> Reply:
    if reply.proposal is not None:
        return proposal_reply(reply.proposal)
    result = Reply.text(
        reply.text,
        source=reply.source,
        language=reply.language,
        markdown=reply.markdown,
        truncated=reply.truncated,
        clarification=reply.clarification,
    )
    rows = []
    for group in (reply.selection, reply.other_selection):
        if group:
            _choice_page(result, group, rows)
    if rows:
        result.markup = InlineKeyboardMarkup(inline_keyboard=rows)
        result.weather_choice = reply.selection.id
        if reply.other_selection:
            result.other_choice = reply.other_selection.id
    return result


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
        with suppress(TelegramAPIError):
            await callback.answer()
        try:
            _, raw, number = callback.data.split(":", 2)
            page = number.startswith("p")
            number = number.removeprefix("p")
            if len(raw) != 32 or not number.isascii() or not number.isdecimal():
                raise ValueError
            identifier, choice = UUID(hex=raw), int(number)
            if page and (choice % PAGE_SIZE or choice >= MAX_PLACES):
                raise ValueError
            if not page and not 1 <= choice <= MAX_PLACES:
                raise ValueError
        except (ValueError, AttributeError):
            return Reply.text("Выбор недоступен. Запросите погоду снова.")
        owner = RequestOwner(callback.bot.id, callback.from_user.id, event_update.update_id)
        try:
            async with (
                nullcontext(work.session) if work else repository.session(owner.user)
            ) as session:
                if page:
                    labels = await weather_labels(session.connection, owner, identifier)
                    if not labels or choice >= len(labels):
                        return Reply.text(EXPIRED)
                    result = Reply.text("Возможно, вы имели в виду…", weather_choice=identifier)
                    rows = []
                    _choice_page(result, WeatherSelection(identifier, tuple(labels), choice), rows)
                    result.markup = InlineKeyboardMarkup(inline_keyboard=rows)
                    return result
                reply = await agent.select_weather(session, owner, identifier, choice)
        except (BusyError, *DB_ERRORS):
            return Reply.text("Не удалось обработать выбор. Попробуйте позже.")
        if reply is None:
            return Reply.text("Выбор недоступен. Запросите погоду снова.")
        else:
            return format_reply(reply)

    return router
