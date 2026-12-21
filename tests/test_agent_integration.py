import json
import os
from datetime import UTC, datetime, timedelta
from pathlib import Path
from unittest.mock import AsyncMock

import pytest
from aiogram import Bot, Dispatcher
from aiogram.methods import SendMessage
from aiogram.types import CallbackQuery, Chat, Message, Update, User
from test_integration import database as database

from app.agent import Agent
from app.agent_audit import RequestOwner, consume_weather_choice, last_decision, save_weather_choice
from app.agent_mcp import MCPTools, server_parameters
from app.db import create_pool
from app.dialogue import Dialogue
from app.handlers.agent import create_agent_router
from app.handlers.assistant import create_router
from app.handlers.reminders import create_reminder_router
from app.llm import Completion, LLMClient, ToolCall, ToolCallCompletion
from app.reminder_client import ReminderMCPClient, reminder_server_parameters
from app.reminders import ReminderActions
from app.storage import Repository

pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(
        os.environ.get("RUN_INTEGRATION") != "1", reason="Требуется PostgreSQL Docker"
    ),
]


@pytest.fixture
def archived_schedule():
    directory = Path(__file__).resolve().parents[1] / "docs/evaluation"
    return json.loads((directory / "lab2-run-2026-12-19.json").read_bytes())


async def test_telegram_route_tools_and_why_use_real_stdio_and_private_audit(
    database, archived_schedule
):
    settings, *_ = database
    async with await create_pool(settings) as pool:
        repository = Repository(pool, settings)
        await repository.initialize()
        bot = Bot(settings.bot_token)
        bot.session = AsyncMock()
        client = AsyncMock(spec=LLMClient)
        mcp = MCPTools(server_parameters(settings))
        dialogue = Dialogue(client, settings)
        reminders = ReminderActions(pool, settings.bot_token)
        writer = ReminderMCPClient(reminder_server_parameters(settings))
        agent = Agent(dialogue, mcp, reminders)
        dispatcher = Dispatcher()
        dispatcher.include_router(create_reminder_router(reminders, writer, pool))
        dispatcher.include_router(create_agent_router(repository, agent))
        dispatcher.include_router(create_router(repository, dialogue, agent))

        async def send(value, *, owner=41, update=1, callback=False):
            bot.session.reset_mock()
            user = User(id=owner, first_name="Synthetic", is_bot=False)
            message = Message(
                message_id=1,
                date=datetime.now(UTC),
                chat=Chat(id=owner, type="private"),
                from_user=user,
                text=None if callback else value,
            )
            event = (
                Update(
                    update_id=update,
                    callback_query=CallbackQuery(
                        id="callback",
                        from_user=user,
                        chat_instance="instance",
                        message=message,
                        data=value,
                    ),
                )
                if callback
                else Update(update_id=update, message=message)
            )
            await dispatcher.feed_update(bot, event)
            return [
                call.args[1]
                for call in bot.session.call_args_list
                if isinstance(call.args[1], SendMessage)
            ]

        try:
            # The failed run stores only the outcome. Use synthetic prose, then
            # replay the real tool proposal from the earlier successful run.
            case = archived_schedule["cases"]["schedule_3"]
            (proposal,) = case["proposed_calls"]
            agent.clock = lambda: datetime.fromisoformat(archived_schedule["conditions"]["now"])
            client.structured_arguments.return_value = {"kind": "schedule", "date": "2026-10-18"}
            client.complete_with_tools.side_effect = [
                Completion("Вероятно, занятий не будет.", {}, "stop"),
                ToolCallCompletion((ToolCall("sun", **proposal),), None, {}),
                Completion('{"order":"original"}', {}, "stop"),
            ]
            response = (await send(case["query"], owner=43, update=9))[0].text
            assert "2026-10-18" in response and "Занятий нет." in response
            assert "TEST-01" in response and "Вероятно" not in response
            why = (await send("/why", owner=43, update=10))[0].text
            assert "get_schedule" in why and "2026-10-18" in why
            assert await pool.fetchval("SELECT count(*) FROM agent_clarifications") == 0
            assert await pool.fetchval("SELECT count(*) FROM pending_reminders") == 0
            agent.clock = lambda: datetime.now(UTC)
            assert (await send("/why"))[0].text == "Решений по вашим запросам пока нет."
            tools = (await send("/tools"))[0].text
            assert "Текущая погода Open-Meteo" in tools
            assert "get_schedule" in tools and "(чтение)" in tools
            assert "add_reminder" in tools and "нужно подтверждение" in tools

            client.structured_arguments.return_value = {"dates": ["2026-10-12"]}
            client.complete_with_tools.side_effect = [
                ToolCallCompletion(
                    (ToolCall("week1", "get_schedule", {"date": "2026-10-12"}),), None, {}
                ),
                Completion('{"order":"original"}', {}, "stop"),
            ]
            response = (await send("Пары 12 октября 2026. СЕКРЕТНАЯ_ФРАЗА", update=2))[0].text
            assert "09:00–10:30" in response and "Алгоритмы" in response
            audit = await last_decision(pool, bot.id, 41)
            assert audit["action"] == "read"
            assert audit["tools"] == ["get_schedule"] and "2026-10-12" in audit["arguments"]
            assert "СЕКРЕТНАЯ_ФРАЗА" not in str(audit)
            assert await last_decision(pool, bot.id + 1, 41) is None
            assert (await send("/why", owner=42))[0].text == "Решений по вашим запросам пока нет."
            assert "2026-10-12" in (await send("/why"))[0].text
            await send("/tools")
            assert await last_decision(pool, bot.id, 41) == audit

            await send("/timezone UTC")
            future = (datetime.now(UTC) + timedelta(days=1)).replace(microsecond=0, tzinfo=None)
            client.structured_arguments.return_value = {
                "kind": "local",
                "local_time": future.isoformat(),
            }
            client.complete_with_tools.side_effect = [
                ToolCallCompletion(
                    (
                        ToolCall(
                            "r",
                            "add_reminder",
                            {"text": "проверить", "remind_at": future.isoformat()},
                        ),
                    ),
                    None,
                    {},
                ),
            ]
            offer = (await send(f"Напомни проверить {future.isoformat()}", update=3))[0]
            assert offer.reply_markup is not None
            assert await pool.fetchval("SELECT count(*) FROM reminders") == 0
            button = offer.reply_markup.inline_keyboard[0][0]
            assert button.callback_data.startswith("remind:yes:")
            confirmed = (await send(button.callback_data, update=4, callback=True))[0].text
            assert "Напоминание сохранено." in confirmed
            assert await pool.fetchval("SELECT count(*) FROM reminders") == 1
            assert (await last_decision(pool, bot.id, 41))["reason"] == "confirmed"
            assert "владелец подтвердил" in (await send("/why"))[0].text
        finally:
            await bot.session.close()


async def test_weather_choice_is_single_use_owner_scoped_and_expires(database):
    settings, *_ = database
    async with await create_pool(settings) as pool:
        await Repository(pool, settings).initialize()
        owner = RequestOwner(100, 40, 1)
        await pool.execute("INSERT INTO assistant_users (user_id) VALUES (40), (41)")
        async with pool.acquire() as connection:
            choice = await save_weather_choice(connection, owner, "Казань", [123, 456])
            assert (
                await consume_weather_choice(connection, RequestOwner(100, 41, 2), choice, 2)
                is None
            )
            assert (
                await consume_weather_choice(connection, RequestOwner(101, 40, 2), choice, 2)
                is None
            )
            assert await consume_weather_choice(connection, owner, choice, 3) is None
            assert await consume_weather_choice(connection, owner, choice, 2) == ("Казань", 456)
            assert await consume_weather_choice(connection, owner, choice, 2) is None
            expired = await save_weather_choice(connection, owner, "Казань", [123, 456])
            await connection.execute("UPDATE weather_choices SET expires_at = clock_timestamp()")
            assert await consume_weather_choice(connection, owner, expired, 1) is None
