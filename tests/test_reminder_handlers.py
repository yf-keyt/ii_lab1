import re
from datetime import UTC, datetime, timedelta
from unittest.mock import AsyncMock
from uuid import uuid4

import pytest
from aiogram import Bot, Dispatcher
from aiogram.methods import AnswerCallbackQuery, SendMessage
from aiogram.types import CallbackQuery, Chat, Message, Update, User

from app.access_policy import REMINDER_CONFIRMATION
from app.handlers.reminders import create_reminder_router
from app.reminder_client import ReminderMCPClient
from app.reminder_time import ReminderQuery, ReminderReceipt
from app.reminders import AuthorizedReminder, Proposal, ReminderActions
from app.tool_contracts import ToolDataError

TOKEN = "123456789:ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijk"


@pytest.fixture
async def harness():
    bot = Bot(TOKEN)
    bot.session = AsyncMock()
    actions = AsyncMock(spec=ReminderActions)
    writer = AsyncMock(spec=ReminderMCPClient)
    dispatcher = Dispatcher()
    dispatcher.include_router(create_reminder_router(actions, writer))

    async def dispatch(text=None, *, data=None, actor=41, chat=41, chat_type="private"):
        bot.session.reset_mock()
        user = User(id=actor, first_name="Synthetic", is_bot=False)
        message = Message(
            message_id=1,
            date=datetime.now(UTC),
            chat=Chat(id=chat, type=chat_type),
            from_user=user,
            text=text,
        )
        update = (
            Update(update_id=88, message=message)
            if data is None
            else Update(
                update_id=89,
                callback_query=CallbackQuery(
                    id="callback",
                    from_user=user,
                    chat_instance="instance",
                    message=message,
                    data=data,
                ),
            )
        )
        await dispatcher.feed_update(bot, update)
        return [call.args[1] for call in bot.session.call_args_list]

    yield dispatch, actions, writer
    await bot.session.close()


async def test_timezone_commands_and_errors(harness):
    dispatch, actions, writer = harness
    actions.timezone_for.return_value = None
    assert (await dispatch("/timezone"))[0].text.startswith("Сначала укажите")
    actions.set_timezone.return_value = False
    result = await dispatch("/timezone Europe/Moscow")
    actions.set_timezone.assert_awaited_once_with(41, "Europe/Moscow")
    assert re.fullmatch(r"Часовой пояс: Europe/Moscow\. Сейчас \d\d:\d\d\.", result[0].text)
    actions.timezone_for.return_value = "Europe/Moscow"
    assert (await dispatch("/timezone"))[0].text.startswith("Часовой пояс: Europe/Moscow.")
    actions.set_timezone.side_effect = ToolDataError("invalid_timezone")
    assert (await dispatch("/timezone No/Such_Zone"))[0].text.startswith("Укажите зону IANA")
    writer.consume.assert_not_awaited()


async def test_reminder_handler_uses_update_metadata_and_requires_callback(harness):
    dispatch, actions, writer = harness
    identifier = uuid4()
    moment = datetime.now(UTC) + timedelta(days=1)
    actions.prepare.return_value = Proposal(identifier, "поесть", moment, "UTC", "pending")
    issued = AuthorizedReminder(ReminderQuery(text="поесть", remind_at=moment.isoformat()), {})
    actions.decide.return_value = issued
    receipt = ReminderReceipt(reminder_id=uuid4(), remind_at=moment, timezone="UTC", created=True)
    writer.consume.return_value = receipt

    messages = await dispatch("/remind 2027-01-03T08:30 | поесть")
    actions.prepare.assert_awaited_once_with(123456789, 88, 41, " поесть", "2027-01-03T08:30")
    assert len(messages) == 1 and isinstance(messages[0], SendMessage)
    assert "поесть" in messages[0].text and "(UTC)" in messages[0].text
    buttons = messages[0].reply_markup.inline_keyboard[0]
    assert [button.text for button in buttons] == ["Подтвердить", "Отменить"]
    assert all(len(button.callback_data.encode()) <= 64 for button in buttons)
    writer.consume.assert_not_awaited()

    result = await dispatch(data=buttons[0].callback_data)
    actions.decide.assert_awaited_once_with(123456789, 41, identifier, confirm=True)
    writer.consume.assert_awaited_once_with(issued, access=REMINDER_CONFIRMATION)
    assert isinstance(result[0], AnswerCallbackQuery)
    assert str(receipt.reminder_id) in result[1].text
    assert "Напоминание сохранено." in result[1].text

    actions.decide.return_value = None
    assert (await dispatch(data=buttons[1].callback_data))[1].text == "Напоминание отменено."
    assert writer.consume.await_count == 1


async def test_invalid_or_failed_callbacks_do_not_report_success(harness):
    dispatch, actions, writer = harness
    assert (await dispatch("/remind malformed"))[0].text.startswith("Формат:")
    assert not await dispatch("/remind 2027-01-03T08:30 | текст", chat_type="group")
    actions.prepare.assert_not_awaited()
    assert len(await dispatch(data="remind:yes:bad")) == 2
    assert len(await dispatch(data=f"remind:yes:{uuid4().hex}", actor=42)) == 1
    actions.decide.assert_not_awaited()

    callback = f"remind:yes:{uuid4().hex}"
    actions.decide.side_effect = ToolDataError("confirmation_expired")
    assert "истёк" in (await dispatch(data=callback))[1].text
    writer.consume.assert_not_awaited()
    actions.decide.side_effect = None
    actions.decide.return_value = AuthorizedReminder(
        ReminderQuery(text="текст", remind_at="2027-01-03T08:30Z"), {}
    )
    writer.consume.side_effect = ToolDataError("reminder_unavailable")
    assert "Статус записи пока не подтверждён" in (await dispatch(data=callback))[1].text
