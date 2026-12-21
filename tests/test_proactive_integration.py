import asyncio
import json
import logging
import os
from datetime import UTC, datetime, timedelta
from unittest.mock import AsyncMock
from uuid import UUID, uuid4

import pytest
from aiogram import Bot, Dispatcher
from aiogram.methods import AnswerCallbackQuery, SendMessage
from aiogram.types import CallbackQuery, Chat, Message, Update, User
from test_integration import database as database
from test_llm import endpoint as endpoint
from test_llm import tool_call, tool_response
from test_weather import OTHER_KAZAN
from test_weather import weather_api as weather_api

from app import migrate
from app.agent import Agent
from app.agent_mcp import MCPTools, server_parameters
from app.db import create_pool
from app.dialogue import Dialogue
from app.handlers.assistant import create_router
from app.handlers.notifications import (
    CITY_EXPIRED,
    ObservePrivateDestination,
    create_notifications_router,
)
from app.handlers.reminders import create_reminder_router
from app.handlers.traces import TRACE_MISSING, create_trace_router
from app.notifications import Destination, Notifications
from app.reminder_client import ReminderMCPClient, reminder_server_parameters
from app.reminders import ReminderActions
from app.storage import Repository
from app.supervisor import Router, Supervisor
from app.tracing import TraceStore
from app.weather import Weather, WeatherQuery

pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(
        os.environ.get("RUN_INTEGRATION") != "1", reason="Требуется PostgreSQL Docker"
    ),
]


class Telegram:
    def __init__(self, token):
        self.bot = Bot(token)
        self.bot.session = AsyncMock()
        self.dispatcher = Dispatcher()
        self.update_id = 0

    async def send(
        self, value, *, actor=41, chat=9141, chat_type="private", callback=False, sent_at=None
    ):
        self.bot.session.reset_mock()
        self.update_id += 1
        user = User(id=actor, first_name="Synthetic", is_bot=False)
        message = Message(
            message_id=self.update_id,
            date=sent_at or datetime.now(UTC),
            chat=Chat(id=chat, type=chat_type),
            from_user=user,
            text=None if callback else value,
        )
        event = (
            Update(
                update_id=self.update_id,
                callback_query=CallbackQuery(
                    id="callback",
                    from_user=user,
                    chat_instance="instance",
                    message=message,
                    data=value,
                ),
            )
            if callback
            else Update(update_id=self.update_id, message=message)
        )
        await self.dispatcher.feed_update(self.bot, event)
        return [
            call.args[1]
            for call in self.bot.session.call_args_list
            if isinstance(call.args[1], (SendMessage, AnswerCallbackQuery))
        ]

    async def text(self, value, **kwargs):
        return [method.text for method in await self.send(value, **kwargs) if method.text]


async def test_telegram_consent_city_confirmation_and_trusted_delivery(database, weather_api):
    settings, *_ = database
    state, http = weather_api
    state["geo"]["results"].append(OTHER_KAZAN)
    telegram = Telegram(settings.bot_token)
    async with await create_pool(settings) as pool:
        await Repository(pool, settings).initialize()
        service = Notifications(pool, Weather(http))
        telegram.dispatcher.update.outer_middleware(ObservePrivateDestination(service))
        telegram.dispatcher.include_router(create_notifications_router(service))
        reminders = ReminderActions(pool, settings.bot_token)
        telegram.dispatcher.include_router(
            create_reminder_router(
                reminders,
                ReminderMCPClient(reminder_server_parameters(settings)),
                pool,
            )
        )
        bot_id = telegram.bot.id
        target = Destination(bot_id, 41, 9141)
        try:
            await telegram.send("/notifications", actor=77, chat=-10005, chat_type="group")
            assert await pool.fetchval("SELECT count(*) FROM notification_preferences") == 0
            assert "город" in (await telegram.text("/briefing_on"))[0]
            row = await pool.fetchrow("SELECT * FROM notification_preferences WHERE actor_id=41")
            assert row["destination_chat_id"] == 9141
            assert row["city_id"] is None and row["briefing_enabled_at"] is None
            assert "Пример" in (await telegram.text("/city"))[0]
            offered = (await telegram.send("/city Казань, RU"))[0]
            assert "Татарстан" in offered.text and "Кировская область" in offered.text
            assert await pool.fetchval("SELECT latitude FROM notification_preferences") is None
            keyboard = offered.reply_markup.inline_keyboard
            token = keyboard[0][0].callback_data
            assert len(keyboard) == 2 and len(token.encode()) <= 64
            assert (await telegram.text(token, actor=42, callback=True))[-1] == CITY_EXPIRED
            assert (await telegram.text(token, chat=9142, callback=True))[-1] == CITY_EXPIRED
            assert await pool.fetchval("SELECT city_id FROM notification_preferences") is None

            assert "Город сохранён" in (await telegram.text(token, callback=True))[-1]
            assert (await telegram.text(token, callback=True))[-1] == CITY_EXPIRED
            assert "часовой пояс" in (await telegram.text("/briefing_on"))[0]
            assert "Europe/Moscow" in (await telegram.text("/timezone Europe/Moscow"))[0]
            assert "включена" in (await telegram.text("/briefing_on"))[0]
            shown = "\n".join(await telegram.text("/notifications"))
            assert "Татарстан" in shown and "Europe/Moscow" in shown and "включена" in shown
            assert all(value not in shown for value in ("9141", "551487", "55.79", "49.12"))
            before = await pool.fetchrow(
                "SELECT briefing_enabled_at,briefing_revision FROM notification_preferences"
            )
            await telegram.text("/briefing_on")
            assert (
                await pool.fetchrow(
                    "SELECT briefing_enabled_at,briefing_revision FROM notification_preferences"
                )
                == before
            )
            assert "отключена" in (await telegram.text("/briefing_off"))[0]
            await telegram.text("/briefing_off")
            unregistered = Destination(bot_id, 41, 9142)
            assert await service.preferences(unregistered) is None
            disabled = await pool.fetchrow(
                "SELECT briefing_enabled_at,briefing_revision FROM notification_preferences"
            )
            assert disabled["briefing_enabled_at"] is None
            assert disabled["briefing_revision"] == before["briefing_revision"] + 1
            assert (await service.preferences(target))["enabled"] is False
            assert {kind for kind, _ in state["requests"]} == {"geo"}
        finally:
            await telegram.bot.session.close()


async def test_city_expiry_races_replacement_and_no_inferred_legacy_destination(
    database, weather_api, monkeypatch
):
    settings, *_ = database
    state, http = weather_api
    target = Destination(100, 41, 9141)
    other_bot = Destination(101, 41, 9141)
    async with await create_pool(settings) as pool:
        steps = migrate._load_migrations()
        with monkeypatch.context() as patch:
            patch.setattr(migrate, "_load_migrations", lambda: steps[:6])
            await Repository(pool, settings).initialize()
        await pool.execute("INSERT INTO assistant_users (user_id, timezone) VALUES (41, 'UTC')")
        await Repository(pool, settings).initialize()
        service = Notifications(pool, Weather(http))
        assert await service.preferences(target) is None
        now = datetime.now(UTC)
        await service.observe(target, now, 22)
        await service.observe(Destination(100, 41, 1111), now - timedelta(seconds=1), 23)
        assert await service.preferences(target) is not None
        assert await service.preferences(other_bot) is None
        query = WeatherQuery(city="Казань")
        previous = await service.offer_city(target, query)
        expired = await service.offer_city(target, query)
        assert await service.confirm_city(target, previous.id, 1) is None
        await pool.execute(
            "UPDATE notification_city_choices SET expires_at = clock_timestamp() WHERE id=$1",
            expired.id,
        )
        assert await service.confirm_city(target, expired.id, 1) is None
        await service.prune_choices()
        assert await pool.fetchval("SELECT count(*) FROM notification_city_choices") == 0
        choice = await service.offer_city(target, query)
        assert await service.confirm_city(target, choice.id, 0) is None
        assert await service.confirm_city(target, choice.id, 2) is None
        assert await service.confirm_city(other_bot, choice.id, 1) is None
        state["geo"]["results"][0]["admin1"] = "Изменённый регион"
        assert await service.confirm_city(target, choice.id, 1) is None
        state["geo"]["results"][0]["admin1"] = "Татарстан"
        attempts = await asyncio.gather(
            service.confirm_city(target, choice.id, 1), service.confirm_city(target, choice.id, 1)
        )
        assert sorted(value for value in attempts if value is not None) == [
            "Казань, Россия, Татарстан"
        ]
        row = await pool.fetchrow("SELECT city_id,latitude,longitude FROM notification_preferences")
        assert tuple(row) == (551487, 55.79, 49.12)
        assert await pool.fetchval("SELECT count(*) FROM notification_city_choices") == 0
        state["geo"]["results"] = []
        assert await service.offer_city(target, WeatherQuery(city="Нет такого места")) is None
        assert (await service.preferences(target))["city_label"] == "Казань, Россия, Татарстан"


async def test_trace_telegram_is_owner_scoped_and_filters_provider_and_dialogue_data(
    database, endpoint, caplog
):
    caplog.set_level(logging.INFO, logger="app.llm")
    settings, *_ = database
    response, llm = endpoint
    telegram = Telegram(settings.bot_token)
    bot_id = telegram.bot.id
    async with await create_pool(settings) as pool:
        repository = Repository(pool, settings)
        await repository.initialize()
        traces = TraceStore(pool, 14)
        dialogue = Dialogue(llm, llm.settings)
        agent = Agent(
            dialogue,
            MCPTools(server_parameters(settings)),
            ReminderActions(pool, settings.bot_token),
            supervisor=Supervisor(Router(llm)),
            traces=traces,
        )
        telegram.dispatcher.include_router(create_trace_router(traces))
        telegram.dispatcher.include_router(create_router(repository, dialogue, agent))
        try:
            assert await telegram.text("/trace last") == [TRACE_MISSING]
            assert "UUID" in (await telegram.text("/trace not-a-uuid"))[0]
            route = {"target": "schedule", "confidence": 0.9, "reason": "week"}
            wire = tool_response(
                [tool_call(json.dumps(route), name="select_route", call_id="SECRET_TOOL_CALL")]
            )
            response["body"] = {**wire, "usage": {"prompt_tokens": 0}}
            assert "неделю" in (await telegram.text("Пары на этой неделе. PRIVATE_SENTENCE"))[0]
            rows = await traces.read(bot_id, 41, None)
            by_name = {(row["component"], row["operation"]): row for row in rows}
            assert by_name["assistant", "request"]["parent_span_id"] is None
            assert (
                by_name["router", "classify"]["parent_span_id"]
                == by_name["supervisor", "route"]["span_id"]
            )
            assert (
                by_name["llm", "complete"]["parent_span_id"]
                == by_name["router", "classify"]["span_id"]
            )
            assert (
                by_name["mcp", "read_resource"]["parent_span_id"]
                == by_name["schedule", "answer"]["span_id"]
            )
            assert (
                by_name["llm", "complete"]["input_tokens"],
                by_name["llm", "complete"]["output_tokens"],
            ) == (
                0,
                None,
            )
            if os.environ.get("LAB3_TRACE_EXAMPLE") == "1":
                positions = {row["span_id"]: row["position"] for row in rows}
                evidence = [
                    {
                        "position": row["position"],
                        "parent_position": positions.get(row["parent_span_id"]),
                        "component": row["component"],
                        "operation": row["operation"],
                        "duration_ms": row["duration_ms"],
                        "status": row["status"],
                        "input_tokens": row["input_tokens"],
                        "output_tokens": row["output_tokens"],
                    }
                    for row in rows
                ]
                print("TRACE_EVIDENCE", json.dumps(evidence, ensure_ascii=False))
            identifier = by_name["assistant", "request"]["trace_id"]
            assert isinstance(identifier, UUID)
            pretty = "\n".join(await telegram.text("/trace last"))
            assert str(identifier) in pretty and "токены 0 / —" in pretty and "мс" in pretty
            assert await telegram.text(f"/trace {identifier}") == [pretty]
            assert await telegram.text(f"/trace {identifier}", actor=42) == [TRACE_MISSING]
            assert await telegram.text(f"/trace {uuid4()}") == [TRACE_MISSING]
            assert await traces.read(bot_id + 1, 41, identifier) == []

            response.update(status=503, body={"error": "SECRET_PROVIDER_RESPONSE"})
            assert "недоступен" in (await telegram.text("PRIVATE_FAILURE"))[0]
            failed = await traces.read(bot_id, 41, None)
            assert failed[0]["trace_status"] == "failed"
            assert any(row["error_code"] == "llm_unavailable" for row in failed)
            assert all(
                row["input_tokens"] is None and row["output_tokens"] is None for row in failed
            )
            assert "llm_end" in caplog.text
            everything = str(await pool.fetch("SELECT * FROM spans")) + caplog.text
            assert all(
                secret not in everything
                for secret in (
                    "PRIVATE_SENTENCE",
                    "PRIVATE_FAILURE",
                    "SECRET_PROVIDER_RESPONSE",
                    "SECRET_TOOL_CALL",
                    "fake-key",
                    "Выбирай только маршрут",
                )
            )
            await pool.execute(
                "UPDATE traces SET started_at = now() - interval '15 days' WHERE trace_id=$1",
                identifier,
            )
            assert await telegram.text(f"/trace {identifier}") == [TRACE_MISSING]
            assert await traces.prune() == 1
            assert (
                await pool.fetchval("SELECT count(*) FROM spans WHERE trace_id=$1", identifier) == 0
            )
            assert (await traces.read(bot_id, 41, None))[0]["trace_status"] == "failed"
        finally:
            await telegram.bot.session.close()
