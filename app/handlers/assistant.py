import logging

import asyncpg
from aiogram import F, Router
from aiogram.enums import ChatAction
from aiogram.filters import Command, CommandObject, CommandStart
from aiogram.types import Message, Update
from aiogram.utils.chat_action import ChatActionSender

from app.agent import Agent
from app.agent_audit import RequestOwner
from app.context import InputTooLong
from app.delivery import Reply, Work
from app.dialogue import Dialogue
from app.formatting import FormattedChunk
from app.handlers.agent import format_reply
from app.llm import LLMError
from app.storage import BusyError, Repository

logger = logging.getLogger(__name__)
START_TEXT = (
    "AI-ассистент студента.\n"
    "/study — вопросы по программированию\n"
    "/translate — перевод, например «Скажи по-французски: до завтра»\n"
    "/review — проверка кода\n"
    "/settings — настройки; /settings 0.3 — изменить temperature\n"
    "/retry — доставить сохранённый ответ без новой генерации\n"
    "/reset — сбросить историю, язык и неподтверждённые предложения\n"
    "/timezone Europe/Moscow — задать часовой пояс\n"
    "/remind YYYY-MM-DDTHH:MM | текст — подготовить напоминание\n"
    "/tools — доступные инструменты; /why — последнее решение\n"
    "Сообщения сохраняются в базе и передаются LLM-провайдеру для ответа. "
    "Не отправляйте секреты."
)
ERRORS = {
    "timeout": "Модель не ответила вовремя. Попробуйте позже.",
    "quota": "Лимит запросов к модели исчерпан. Попробуйте позже.",
    "invalid": "Модель вернула некорректный ответ. Попробуйте ещё раз.",
    "unavailable": "Сервис модели недоступен. Попробуйте позже.",
}


TEMPERATURES = {"0.0": 0.0, "0.3": 0.3, "0.7": 0.7, "1.0": 1.0}


def create_router(repository: Repository, dialogue: Dialogue, agent: Agent | None = None) -> Router:
    router = Router(name="assistant")
    router.message.filter(F.chat.type == "private", F.from_user, ~F.from_user.is_bot, F.text)

    @router.message.middleware()
    async def dispatch(handler, message, data):
        async def produce():
            try:
                return await handler(message, data)
            except InputTooLong:
                return Reply.text("Сообщение слишком длинное для контекста. Сократите его.")
            except LLMError as error:
                if work and work.health:
                    work.health.llm.record(error.kind)
                return Reply.text(ERRORS[error.kind])

        work = data.get("work")
        command = data.get("command")
        if (
            command
            and command.command == "settings"
            and command.args
            and command.args.strip() not in TEMPERATURES
        ):
            error = Reply.text("Допустимые значения: /settings 0.0, 0.3, 0.7 или 1.0.")
            if work:
                return error
            await error.send_part(message.bot, message.chat.id, 0)
            return
        if work:
            data["session"] = work.session
            return await produce()

        # Direct Dispatcher entry point. Production polling already owns the session.
        try:
            async with repository.session(message.from_user.id) as session:
                data["session"] = session
                if agent is not None:
                    work = await Work.direct(session, message.bot, data["event_update"])
                    if work is not None:
                        data["work"] = work
                        await work.run(message.bot, produce)
                else:
                    reply = await produce()
                    for index in range(len(reply.parts)):
                        await reply.send_part(message.bot, message.chat.id, index)
                    await reply.commit_turn(session)
        except BusyError:
            await message.answer("Предыдущий запрос ещё обрабатывается. Повторите позже.")
        except (asyncpg.PostgresError, asyncpg.InterfaceError, OSError, TimeoutError):
            logger.error("storage_operation_failed")
            await message.answer("Не удалось обработать запрос. Попробуйте позже.")

    @router.message(CommandStart())
    async def start(message: Message):
        return Reply.text(START_TEXT)

    async def respond(message, session, request, event_update, work):
        async with ChatActionSender(
            bot=message.bot, chat_id=message.chat.id, action=ChatAction.TYPING
        ):
            if agent:
                owner = RequestOwner(message.bot.id, message.from_user.id, event_update.update_id)
                result = await agent.respond(session, owner, request, sent_at=message.date)
                if work and work.health:
                    if result.decision.reason in {"mcp_unavailable", "mcp_invalid_result"}:
                        work.health.mcp.record("unavailable")
                    elif result.decision.action == "read" and result.decision.outcome == "ok":
                        work.health.mcp.record("ok")
                return format_reply(result)
            preferences = await session.preferences()
            answer, language = await dialogue.generate(session, request)
            return Reply.text(
                answer.text,
                source=request,
                language=language,
                markdown=preferences.mode != "translate",
                truncated=answer.finish_reason == "length",
            )

    @router.message(Command("study", "translate", "review"))
    async def mode(
        message: Message, command: CommandObject, event_update: Update, session, work=None
    ):
        target = command.command
        request = command.args if target == "translate" else None
        changed = (await session.preferences()).mode != target
        if changed:
            await session.set_mode(target)
        notice = f"Режим: /{target}. История " + ("очищена." if changed else "сохранена.")
        if request:
            reply = await respond(message, session, request, event_update, work)
            if changed:
                reply.parts.insert(0, FormattedChunk(notice, []))
            return reply
        reply = Reply.text(notice)
        if target == "translate":
            reply.parts.append(
                FormattedChunk(
                    "Пришлите текст и пожелание о языке своими словами. "
                    "Например, «Как сказать по-французски добрый день?»",
                    [],
                )
            )
        return reply

    @router.message(Command("reset"))
    async def reset(message: Message, session):
        await session.reset()
        return Reply.text(
            "История и язык перевода сброшены. Незавершённые предложения отменены. "
            "Режим, temperature, часовой пояс и созданные напоминания сохранены."
        )

    @router.message(Command("retry"))
    async def retry(message: Message, work=None):
        if work:
            return await work.retry()
        return Reply.text("Нет сохранённого ответа для повторной отправки.")

    @router.message(Command("settings"))
    async def settings(message: Message, command: CommandObject, session):
        if command.args:
            await session.set_temperature(TEMPERATURES[command.args.strip()])
        prefs = await session.preferences()
        summary = (
            f"Режим: /{prefs.mode}\nМодель: {dialogue.settings.llm_model}\n"
            f"temperature: {prefs.temperature:.1f}"
        )
        if prefs.mode == "translate" and prefs.translation_language:
            summary += f"\nЯзык перевода: {prefs.translation_language}."
        return Reply.text(summary)

    @router.message(F.text)
    async def text(message: Message, event_update: Update, session, work=None):
        if not message.text.strip():
            return Reply.text("Отправьте непустое текстовое сообщение.")
        if message.text.startswith("/"):
            return Reply.text("Неизвестная команда. Список команд: /start.")
        return await respond(message, session, message.text, event_update, work)

    return router
