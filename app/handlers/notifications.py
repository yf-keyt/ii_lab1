"""Telegram-команды выбора города, согласия и просмотра настроек."""

import logging
from uuid import UUID

from aiogram import BaseMiddleware, F, Router
from aiogram.filters import Command, CommandObject
from aiogram.types import CallbackQuery, InlineKeyboardButton, InlineKeyboardMarkup, Message, Update
from pydantic import ValidationError

from app.notifications import MAX_CITY_CHOICES, Destination, Notifications
from app.tool_contracts import ToolDataError
from app.tracing import DB_ERRORS
from app.weather import WeatherQuery

logger = logging.getLogger(__name__)
UNAVAILABLE = "Настройки уведомлений недоступны. Попробуйте позже."
CITY_EXPIRED = "Выбор города недоступен. Повторите /city."
BRIEFING_MESSAGES = {
    "enabled": "Ежедневная сводка включена.",
    "disabled": "Ежедневная сводка отключена. Уже начатая отправка может завершиться.",
    "city_required": "Сначала укажите и подтвердите город командой /city.",
    "timezone_required": "Сначала задайте часовой пояс командой /timezone.",
    "missing": UNAVAILABLE,
}


class ObservePrivateDestination(BaseMiddleware):
    def __init__(self, service: Notifications):
        self.service = service

    async def __call__(self, handler, event: Update, data):
        message = event.message
        if (
            message is not None
            and message.chat.type == "private"
            and message.sender_chat is None
            and message.from_user is not None
            and not message.from_user.is_bot
            and message.chat.id > 0
        ):
            target = Destination(data["bot"].id, message.from_user.id, message.chat.id)
            try:
                await self.service.observe(target, message.date, event.update_id)
            except DB_ERRORS:
                logger.warning("notification_destination_write_failed")
        return await handler(event, data)


def _target(message: Message) -> Destination:
    return Destination(message.bot.id, message.from_user.id, message.chat.id)


def create_notifications_router(service: Notifications) -> Router:
    router = Router(name="notifications")
    router.message.filter(F.chat.type == "private", F.from_user, ~F.from_user.is_bot, F.text)

    @router.message(Command("city"))
    async def city(message: Message, command: CommandObject) -> None:
        try:
            query = WeatherQuery(city=command.args or "")
        except ValidationError:
            await message.answer(
                "Укажите город и при необходимости страну. Пример /city Казань, RU"
            )
            return
        try:
            offer = await service.offer_city(_target(message), query)
        except ToolDataError as exc:
            await message.answer(str(exc), parse_mode=None)
            return
        except DB_ERRORS:
            await message.answer(UNAVAILABLE)
            return
        if offer is None:
            await message.answer("Город не найден. Уточните название, страну или регион.")
            return
        lines, rows = [], []
        for index, label in enumerate(offer.labels, start=1):
            lines.append(f"{index}. {label}")
            rows.append(
                [
                    InlineKeyboardButton(
                        text=f"Выбрать {index}", callback_data=f"notify-city:{offer.id.hex}:{index}"
                    )
                ]
            )
        await message.answer(
            "\n".join(["Подтвердите город для сводки.", *lines]),
            parse_mode=None,
            reply_markup=InlineKeyboardMarkup(inline_keyboard=rows),
        )

    @router.callback_query(F.data.startswith("notify-city:"))
    async def choose_city(callback: CallbackQuery) -> None:
        message = callback.message
        if (
            not isinstance(message, Message)
            or message.chat.type != "private"
            or callback.from_user.is_bot
        ):
            await callback.answer(CITY_EXPIRED)
            return
        try:
            _, raw, number = callback.data.split(":", 2)
            if len(raw) != 32 or not number.isascii() or not number.isdecimal():
                raise ValueError
            identifier, index = UUID(hex=raw), int(number)
            if not 1 <= index <= MAX_CITY_CHOICES or number != str(index):
                raise ValueError
        except ValueError:
            await callback.answer(CITY_EXPIRED)
            return
        await callback.answer()
        target = Destination(callback.bot.id, callback.from_user.id, message.chat.id)
        try:
            label = await service.confirm_city(target, identifier, index)
        except ToolDataError as exc:
            await message.answer(str(exc), parse_mode=None)
            return
        except DB_ERRORS:
            await message.answer(UNAVAILABLE)
            return
        await message.answer(
            f"Город сохранён. {label}" if label is not None else CITY_EXPIRED, parse_mode=None
        )

    @router.message(Command("briefing_on", "briefing_off"))
    async def briefing(message: Message, command: CommandObject) -> None:
        if command.args:
            await message.answer(f"Используйте /{command.command} без аргументов.")
            return
        try:
            status = await service.set_briefing(_target(message), command.command == "briefing_on")
        except DB_ERRORS:
            await message.answer(UNAVAILABLE)
            return
        await message.answer(BRIEFING_MESSAGES[status], parse_mode=None)

    @router.message(Command("notifications"))
    async def notifications(message: Message) -> None:
        try:
            prefs = await service.preferences(_target(message))
        except DB_ERRORS:
            await message.answer(UNAVAILABLE)
            return
        if prefs is None:
            await message.answer(UNAVAILABLE)
            return
        status = "включена" if prefs["enabled"] else "выключена"
        await message.answer(
            f"Город: {prefs['city_label'] or 'не задан'}\n"
            f"Часовой пояс: {prefs['timezone'] or 'не задан'}\n"
            f"Ежедневная сводка: {status}",
            parse_mode=None,
        )

    return router
