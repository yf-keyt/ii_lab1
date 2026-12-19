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
from app.dialogue import Dialogue
from app.formatting import render_answer
from app.handlers.agent import show_reply
from app.llm import LLMError
from app.storage import BusyError, Repository

logger = logging.getLogger(__name__)
START_TEXT = (
    "AI-ассистент студента.\n"
    "/study — вопросы по программированию\n"
    "/translate — перевод, например «Скажи по-французски: до завтра»\n"
    "/review — проверка кода\n"
    "/settings — настройки; /settings 0.3 — изменить temperature\n"
    "/reset — очистить историю\n"
    "/timezone Europe/Moscow — задать часовой пояс\n"
    "/remind YYYY-MM-DDTHH:MM | текст — подготовить напоминание\n"
    "/tools — доступные инструменты; /why — последнее решение\n"
    "/trace last — технические этапы последнего текстового запроса\n"
    "/city Казань, RU — выбрать город для сводки\n"
    "/briefing_on и /briefing_off — включить или отключить сводку\n"
    "/notifications — настройки уведомлений\n"
    "Сообщения сохраняются в базе и передаются LLM-провайдеру для ответа. "
    "Не отправляйте секреты."
)
ERRORS = {
    "timeout": "Модель не ответила вовремя. Попробуйте позже.",
    "quota": "Лимит запросов к модели исчерпан. Попробуйте позже.",
    "invalid": "Модель вернула некорректный ответ. Попробуйте ещё раз.",
    "unavailable": "Сервис модели недоступен. Попробуйте позже.",
}


def create_router(repository: Repository, dialogue: Dialogue, agent: Agent | None = None) -> Router:
    router = Router(name="assistant")
    router.message.filter(F.chat.type == "private", F.from_user, ~F.from_user.is_bot, F.text)

    async def handle(message: Message, action, *, typing: bool = False) -> None:
        try:
            async with repository.session(message.from_user.id) as session:
                if typing:
                    async with ChatActionSender(
                        bot=message.bot, chat_id=message.chat.id, action=ChatAction.TYPING
                    ):
                        await action(session)
                else:
                    await action(session)
        except BusyError:
            await message.answer("Предыдущий запрос ещё обрабатывается. Повторите позже.")
        except InputTooLong:
            await message.answer("Сообщение слишком длинное для контекста. Сократите его.")
        except LLMError as exc:
            await message.answer(ERRORS[exc.kind])
        except (asyncpg.PostgresError, asyncpg.InterfaceError, OSError, TimeoutError):
            logger.error("storage_operation_failed")
            await message.answer("Не удалось обработать запрос. Попробуйте позже.")

    @router.message(CommandStart())
    async def start(message: Message) -> None:
        await message.answer(START_TEXT, parse_mode=None)

    async def respond(message: Message, session, request: str, event_update: Update) -> None:
        if agent:
            owner = RequestOwner(message.bot.id, message.from_user.id, event_update.update_id)
            await show_reply(message, await agent.respond(session, owner, request))
            return
        preferences = await session.preferences()
        answer = await dialogue.respond(session, request)
        for part in render_answer(answer.text, markdown=preferences.mode != "translate"):
            await message.answer(part.text, entities=part.entities, parse_mode=None)
        if answer.finish_reason == "length":
            await message.answer("Ответ достиг лимита генерации. Можно попросить продолжить.")

    @router.message(Command("study", "translate", "review"))
    async def mode(message: Message, command: CommandObject, event_update: Update) -> None:
        request = command.args if command.command == "translate" else None

        async def action(session):
            changed = (await session.preferences()).mode != command.command
            if changed:
                await session.set_mode(command.command)
            if changed or not request:
                status = "очищена" if changed else "сохранена"
                await message.answer(
                    f"Режим: /{command.command}. История {status}.", parse_mode=None
                )
            if request:
                await respond(message, session, request, event_update)
            elif command.command == "translate":
                await message.answer(
                    "Пришлите текст и пожелание о языке своими словами. "
                    "Например, «Как сказать по-французски добрый день?»"
                )

        await handle(message, action, typing=bool(request))

    @router.message(Command("reset"))
    async def reset(message: Message) -> None:
        async def action(session):
            await session.reset()
            await message.answer("История очищена. Режим и temperature сохранены.")

        await handle(message, action)

    @router.message(Command("settings"))
    async def settings(message: Message, command: CommandObject) -> None:
        choices = {"0.0": 0.0, "0.3": 0.3, "0.7": 0.7, "1.0": 1.0}
        argument = command.args.strip() if command.args is not None else None
        if argument is not None and argument not in choices:
            await message.answer("Допустимые значения: /settings 0.0, 0.3, 0.7 или 1.0.")
            return

        async def action(session):
            if argument is not None:
                await session.set_temperature(choices[argument])
            preferences = await session.preferences()
            summary = (
                f"Режим: /{preferences.mode}\nМодель: {dialogue.settings.llm_model}\n"
                f"temperature: {preferences.temperature:.1f}"
            )
            if preferences.mode == "translate" and preferences.translation_language:
                summary += f"\nЯзык перевода: {preferences.translation_language}."
            await message.answer(summary, parse_mode=None)

        await handle(message, action)

    @router.message(F.text.startswith("/"))
    async def unknown(message: Message) -> None:
        await message.answer("Неизвестная команда. Список команд: /start.")

    @router.message(F.text)
    async def text(message: Message, event_update: Update) -> None:
        if not message.text.strip():
            await message.answer("Отправьте непустое текстовое сообщение.")
            return

        async def action(session):
            await respond(message, session, message.text, event_update)

        await handle(message, action, typing=True)

    return router
