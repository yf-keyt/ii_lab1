import logging
from contextlib import nullcontext

import asyncpg
from aiogram import F, Router
from aiogram.enums import ChatAction
from aiogram.exceptions import TelegramAPIError, TelegramRetryAfter
from aiogram.filters import Command, CommandObject, CommandStart
from aiogram.types import Message
from aiogram.utils.chat_action import ChatActionSender

from app.context import InputTooLong
from app.dialogue import Dialogue
from app.formatting import FormattedChunk, render_answer
from app.jobs import Limited, Reply, Work
from app.llm import LLMError
from app.storage import BusyError, Repository

logger = logging.getLogger(__name__)
START_TEXT = (
    "AI-ассистент студента.\n"
    "/study — вопросы по программированию\n"
    "/translate — перевод, например «Скажи по-французски: до завтра»\n"
    "/review — проверка кода\n"
    "После /study и /review отправьте текст отдельным сообщением.\n"
    "/settings — настройки, /settings 0.3 — изменить temperature\n"
    "/reset — очистить историю и забыть язык перевода\n"
    "/retry — повторить доставку последнего недоставленного ответа без генерации\n"
    "Запросы выполняются по очереди. Сообщения сохраняются в базе и передаются "
    "LLM-провайдеру. Не отправляйте секреты."
)
ERRORS = {
    "timeout": "Модель не ответила вовремя. Попробуйте позже.",
    "quota": "Провайдер временно ограничил запросы. Попробуйте позже.",
    "invalid": "Модель вернула некорректный ответ. Попробуйте ещё раз.",
    "unavailable": "Сервис модели недоступен. Попробуйте позже.",
    "truncated": "Перевод не поместился в ответ модели. Разделите текст на части.",
}


async def deliver(message, reply, work, session, health):
    parts = render_answer(reply.text, markdown=reply.markdown)
    if reply.notice:
        parts.insert(0, FormattedChunk(reply.notice, []))
    if reply.truncated:
        parts.append(
            FormattedChunk("Ответ достиг лимита генерации. Можно попросить продолжить.", [])
        )
    start = work.row["part"] if work else 0
    for i, part in enumerate(parts[start:], start):
        if work:
            await work.sending()
        try:
            await message.answer(part.text, entities=part.entities, parse_mode=None)
        except TelegramAPIError as error:
            if health:
                health.delivery.record("failed")
                if reply.source is not None:
                    health.answer.record("failed")
            if not work:
                raise
            if (
                isinstance(error, TelegramRetryAfter)
                and error.retry_after <= 60
                and work.row["attempts"] < 2
            ):
                await work.defer(max(1, error.retry_after))
            else:
                await work.failed()
            return
        if health:
            health.delivery.record("ok")
        if work:
            await work.advance(i + 1)
    if work:
        await work.finish(reply)
    elif reply.source is not None:
        await session.save_turn(reply.source, reply.text, language=reply.language)
    if health and reply.source is not None:
        health.answer.record("ok")


def create_router(repository: Repository, dialogue: Dialogue, health=None) -> Router:
    router = Router(name="assistant")
    router.message.filter(F.chat.type == "private", F.from_user, ~F.from_user.is_bot, F.text)

    @router.message.middleware()
    async def dispatch(handler, message, data):
        work: Work | None = data.get("work")
        scope = nullcontext(work.session) if work else repository.session(message.from_user.id)
        try:
            async with scope as session:
                data["session"] = session
                reply = await work.restore() if work else None
                if reply is None:
                    try:
                        reply = await handler(message, data)
                    except InputTooLong:
                        reply = Reply("Сообщение слишком длинное для контекста. Сократите его.")
                    except Limited as error:
                        reply = Reply(str(error))
                    except LLMError as error:
                        if health:
                            health.llm.record(error.kind)
                        if work and error.retry_after:
                            await work.cooldown(error.retry_after)
                            reply = Reply(f"Провайдер ограничил запросы на {error.retry_after} с.")
                        else:
                            reply = Reply(ERRORS[error.kind])
                    if work:
                        await work.cache(reply)
                await deliver(message, reply, work, session, health)
        except BusyError:
            if work:
                raise
            await message.answer("Предыдущий запрос ещё обрабатывается. Повторите позже.")
        except (asyncpg.PostgresError, asyncpg.InterfaceError, OSError, TimeoutError):
            if work:
                raise
            logger.error("storage_operation_failed")
            await message.answer("Не удалось обработать запрос. Попробуйте позже.")

    @router.message(CommandStart())
    async def start(message: Message):
        cfg = dialogue.settings
        return Reply(
            START_TEXT + f"\nЛимит на пользователя — {cfg.user_minute_limit} в минуту "
            f"и {cfg.user_daily_limit} в сутки. Общий — {cfg.minute_limit} в минуту "
            f"и {cfg.daily_limit} в сутки."
        )

    async def respond(message, session, request, work):
        if health and health.provider.snapshot() == "quota":
            raise Limited("У провайдера закончилась бесплатная квота. Попробуйте позже.")
        prefs = await session.preferences()
        async with ChatActionSender(
            bot=message.bot, chat_id=message.chat.id, action=ChatAction.TYPING
        ):
            answer, language = await dialogue.generate(
                session, request, work.reserve if work else None
            )
        if health:
            health.llm.record("ok")
        return Reply(
            answer.text,
            request,
            language,
            prefs.mode != "translate",
            answer.finish_reason == "length",
        )

    @router.message(Command("study", "translate", "review"))
    async def mode(message: Message, command: CommandObject, session, work=None):
        target = command.command
        changed = (await session.preferences()).mode != target
        if changed:
            await session.set_mode(target)
        if target == "translate" and command.args:
            reply = await respond(message, session, command.args, work)
            if changed:
                reply.notice = "Режим: /translate. История очищена."
            return reply
        result = f"Режим: /{target}. История " + ("очищена." if changed else "сохранена.")
        if target == "translate":
            result += "\nПришлите текст и пожелание о языке своими словами."
        elif command.args:
            result += "\nОтправьте текст отдельным сообщением."
        return Reply(result)

    @router.message(Command("reset"))
    async def reset(message: Message, session):
        await session.reset()
        return Reply("История и язык перевода сброшены. Режим и temperature сохранены.")

    @router.message(Command("retry"))
    async def retry(message: Message, work=None):
        if work:
            return await work.retry()
        return Reply("Нет сохранённого ответа для повторной отправки.")

    @router.message(Command("settings"))
    async def settings(message: Message, command: CommandObject, session):
        choices = {"0.0": 0.0, "0.3": 0.3, "0.7": 0.7, "1.0": 1.0}
        argument = command.args.strip() if command.args is not None else None
        if argument is not None:
            if argument not in choices:
                return Reply("Допустимые значения: /settings 0.0, 0.3, 0.7 или 1.0.")
            await session.set_temperature(choices[argument])
        prefs = await session.preferences()
        summary = (
            f"Режим: /{prefs.mode}\nМодель: {dialogue.settings.llm_model}\n"
            f"temperature: {prefs.temperature:.1f}"
        )
        if prefs.mode == "translate" and prefs.translation_language:
            summary += f"\nЯзык перевода: {prefs.translation_language}."
        return Reply(summary)

    @router.message(F.text)
    async def text(message: Message, session, work=None):
        if not message.text.strip():
            return Reply("Отправьте непустое текстовое сообщение.")
        if message.text.startswith("/") and "/" not in message.text.split()[0][1:]:
            return Reply("Неизвестная команда. Список команд: /start.")
        return await respond(message, session, message.text, work)

    return router
