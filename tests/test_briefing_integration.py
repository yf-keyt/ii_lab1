import asyncio
import json
import os
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from unittest.mock import AsyncMock
from uuid import uuid4
from zoneinfo import ZoneInfo

import pytest
from test_integration import database as database
from test_outbound_integration import (
    ACTOR,
    BOT,
    CHAT,
    Clock,
    confirmation,
    legacy_confirmation,
    sender,
)
from test_proactive_integration import Telegram
from test_weather import weather_api as weather_api

from app import migrate
from app import weather as weather_module
from app.agent_mcp import MCPTools, server_parameters
from app.briefing import DailyBriefing
from app.briefing_time import briefing_window
from app.db import create_pool
from app.delivery import NotificationDelivery
from app.handlers.notifications import create_notifications_router
from app.llm import LLMClient
from app.notifications import Destination, Notifications
from app.outbound import DeliveryResult, OutboundQueue
from app.reminders import ReminderActions
from app.specialists import KnowledgeSpecialist, ScheduleSpecialist
from app.storage import Repository
from app.weather import Weather, WeatherQuery

pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(
        os.environ.get("RUN_INTEGRATION") != "1", reason="Требуется PostgreSQL Docker"
    ),
]
SECONDS = timedelta(seconds=1)
DAY = timedelta(days=1)
TZ = "Asia/Tokyo"
TARGET = Destination(BOT, ACTOR, CHAT)


@pytest.fixture
def window():
    day = (datetime.now(UTC) + timedelta(days=3)).date()
    return briefing_window(day, TZ)


async def opt_in(pool, settings, session, *, legacy=False):
    notifications = Notifications(pool, Weather(session))
    await notifications.observe(TARGET, datetime.now(UTC), 1)
    if legacy:
        await pool.execute("UPDATE assistant_users SET timezone=$1 WHERE user_id=$2", TZ, ACTOR)
    else:
        await ReminderActions(pool, settings.bot_token).set_timezone(ACTOR, TZ)
    choice = await notifications.offer_city(TARGET, WeatherQuery(city="Казань, RU"))
    assert await notifications.confirm_city(TARGET, choice.id, 1)
    assert await notifications.set_briefing(TARGET, True) == "enabled"
    return notifications


async def test_full_briefing_uses_real_mcp_local_day_and_only_confirmed_place(
    database, weather_api, window, tmp_path
):
    settings, *_ = database
    state, session = weather_api
    schedule_path = tmp_path / "schedule.json"
    local_previous_utc = window.start.date()
    next_utc = local_previous_utc + DAY
    schedule_path.write_text(
        json.dumps(
            {
                "source": "Фикстура",
                "days": [
                    {
                        "date": local_previous_utc.isoformat(),
                        "lessons": [
                            {"start": "13:00", "end": "14:00", "title": "Вчера", "location": "101"},
                            {
                                "start": "23:30",
                                "end": "23:45",
                                "title": "Идемпотентность",
                                "location": "102",
                            },
                        ],
                    },
                    {
                        "date": next_utc.isoformat(),
                        "lessons": [
                            {
                                "start": "14:00",
                                "end": "14:30",
                                "title": "Алгоритмы",
                                "location": "103",
                            },
                            {
                                "start": "15:00",
                                "end": "15:30",
                                "title": "Завтра",
                                "location": "104",
                            },
                        ],
                    },
                ],
            }
        ),
        encoding="utf-8",
    )
    settings = replace(settings, schedule_path=str(schedule_path), schedule_timezone="UTC")
    parameters = server_parameters(settings)
    parameters.args = [
        "-c",
        "import sys; from app import weather, mcp_server; "
        "weather.GEOCODING_URL, weather.FORECAST_URL = sys.argv[1:]; "
        "raise SystemExit(mcp_server.main())",
        weather_module.GEOCODING_URL,
        weather_module.FORECAST_URL,
    ]
    async with await create_pool(settings) as first, await create_pool(settings) as second:
        await Repository(first, settings).initialize()
        await opt_in(first, settings, session)
        state["requests"].clear()
        state["geo_statuses"] = [
            503
        ]  # Confirmed coordinates do not require a second geocoding call.
        zone = ZoneInfo(TZ)
        await confirmation(
            first, settings, window.start.astimezone(zone), update=1, text="Первое в локальный день"
        )
        await confirmation(
            first, settings, window.end.astimezone(zone), update=2, text="Следующий день"
        )
        await confirmation(
            first,
            settings,
            (window.start - SECONDS).astimezone(zone),
            update=3,
            text="Предыдущий день",
        )
        await confirmation(
            first, settings, window.due.astimezone(zone), bot=BOT + 1, update=4, text="Другой бот"
        )
        clock = Clock(window.due - SECONDS)
        queue = OutboundQueue(first, BOT, clock=clock)
        other = OutboundQueue(second, BOT, clock=clock)
        assert await queue.enqueue_briefings() == 0
        clock.advance(1)
        assert sorted(
            await asyncio.gather(queue.enqueue_briefings(), other.enqueue_briefings())
        ) == [0, 1]
        assert await other.enqueue_briefings() == 0
        mcp = MCPTools(parameters)
        model = AsyncMock(spec=LLMClient)
        service = DailyBriefing(
            first, mcp, ScheduleSpecialist(mcp, None), KnowledgeSpecialist(mcp, model)
        )
        bot = sender()
        worker = NotificationDelivery(queue, bot, service)
        rival = NotificationDelivery(other, bot, service)
        assert sorted(await asyncio.gather(worker.tick(), rival.tick())) == [0, 1]
        message = bot.send_message.call_args.kwargs
        text = message["text"]
        assert message["chat_id"] == CHAT and message["parse_mode"] is None
        assert "Ежедневная сводка" in text and "08:00 +0900 (Asia/Tokyo)" in text
        assert "08:30–08:45 Идемпотентность" in text and "23:00–23:30 Алгоритмы" in text
        assert "00:00 Первое в локальный день" in text
        assert "Вчера" not in text and "Завтра" not in text and "Другой бот" not in text
        assert "Следующий день" not in text and "Предыдущий день" not in text
        assert "Казань" in text and "Open-Meteo" in text and "/idempotency.md#L" in text
        assert not model.complete_with_tools.await_count
        assert [kind for kind, _ in state["requests"]] == ["forecast"]
        assert await worker.tick() == 0
        bot.send_message.assert_awaited_once()
        clock.now = window.due + DAY
        state["forecast"]["current"]["temperature_2m"] = "private invalid data"
        assert await worker.tick() == 1
        partial = bot.send_message.call_args.kwargs["text"]
        assert "00:00–00:30 Завтра" in partial and "Погода недоступна" in partial
        assert "Следующий день" in partial and "Учебный фокус" in partial
        assert "private invalid data" not in partial and ".md#L" in partial


async def test_revocation_during_collection_cancels_authorization_through_telegram(
    database, weather_api, window
):
    settings, *_ = database
    _, session = weather_api
    telegram = Telegram(settings.bot_token)
    async with await create_pool(settings) as first, await create_pool(settings) as second:
        await Repository(first, settings).initialize()
        await opt_in(first, settings, session)
        telegram.dispatcher.include_router(
            create_notifications_router(Notifications(second, Weather(session)))
        )
        clock = Clock(window.due)
        queue = OutboundQueue(first, BOT, clock=clock)
        bot = sender()
        began, stopped = asyncio.Event(), asyncio.Event()

        async def hold(_seed):
            began.set()
            await stopped.wait()
            return "Собранная сводка"

        sources = AsyncMock(spec=DailyBriefing)
        sources.build.side_effect = hold
        worker = NotificationDelivery(queue, bot, sources)
        task = asyncio.create_task(worker.tick())
        try:
            async with asyncio.timeout(5):
                await began.wait()
                messages = await telegram.text("/briefing_off", actor=ACTOR, chat=CHAT)
                assert "отключена" in messages[0] and "Уже начатая" in messages[0]
                stopped.set()
                assert await task == 1
            bot.send_message.assert_not_awaited()
            row = await first.fetchrow("SELECT status, error_code FROM outbound_events")
            assert tuple(row) == ("cancelled", "briefing_revoked")
            assert await first.fetchval("SELECT send_started_at FROM outbound_attempts") is None
        finally:
            stopped.set()
            await asyncio.gather(task, return_exceptions=True)
            await telegram.bot.session.close()


async def test_restart_expiry_timezone_change_and_reuse_of_unsent_date(
    database, weather_api, window, monkeypatch
):
    settings, *_ = database
    _, session = weather_api
    clock = Clock(window.due)
    async with await create_pool(settings) as pool:
        migrations = migrate._load_migrations()
        with monkeypatch.context() as patch:
            patch.setattr(migrate, "_load_migrations", lambda: migrations[:8])
            await Repository(pool, settings).initialize()
        await opt_in(pool, settings, session, legacy=True)
        queue = OutboundQueue(pool, BOT, clock=clock)
        receipt = await legacy_confirmation(pool, settings, window.due.astimezone(ZoneInfo(TZ)))
        assert await queue.enqueue() == 1
        sent = await queue.claim(uuid4())
        assert await queue.authorize(sent) is not None
        assert await queue.finish(sent, DeliveryResult("sent", message_id=1))
        await Repository(pool, settings).initialize()
        assert (
            await pool.fetchval(
                "SELECT status FROM outbound_events WHERE reminder_id=$1", receipt.reminder_id
            )
            == "sent"
        )
        assert await queue.enqueue_briefings() == 1
        old = await pool.fetchval("SELECT id FROM outbound_events WHERE kind='briefing'")
        await ReminderActions(pool, settings.bot_token).set_timezone(ACTOR, "Asia/Seoul")
        assert await queue.enqueue_briefings() == 1
        assert await pool.fetchval("SELECT id FROM outbound_events WHERE kind='briefing'") == old
        assert (
            await pool.fetchval(
                "SELECT briefing_timezone FROM outbound_events WHERE kind='briefing'"
            )
            == "Asia/Seoul"
        )
        clock.now = window.due + 2 * DAY + timedelta(minutes=45)

    async with await create_pool(settings) as pool:
        queue = OutboundQueue(pool, BOT, clock=clock)
        assert await queue.enqueue_briefings() == 1
        assert await queue.recover() == 1
        assert [
            (row["local_date"], row["status"])
            for row in await pool.fetch(
                "SELECT local_date, status FROM outbound_events WHERE kind='briefing' "
                "ORDER BY local_date"
            )
        ] == [(window.date, "missed"), (window.date + 2 * DAY, "pending")]
        lease = await queue.claim(uuid4())
        assert (await queue.prepare_briefing(lease)).window.date == window.date + 2 * DAY
        await ReminderActions(pool, settings.bot_token).set_timezone(ACTOR, "UTC")
        assert await queue.authorize_briefing(lease, "Устаревшая сводка") is None
        assert (
            await pool.fetchval("SELECT status FROM outbound_events WHERE id=$1", lease.event_id)
            == "cancelled"
        )


async def test_exact_cutoff_missing_destination_and_unconfirmed_city(database, weather_api, window):
    settings, *_ = database
    _, session = weather_api
    clock = Clock(window.deadline)
    async with await create_pool(settings) as pool:
        await Repository(pool, settings).initialize()
        notifications = Notifications(pool, Weather(session))
        queue = OutboundQueue(pool, BOT, clock=clock)
        assert await queue.enqueue_briefings() == 0
        await notifications.observe(TARGET, datetime.now(UTC), 1)
        await ReminderActions(pool, settings.bot_token).set_timezone(ACTOR, TZ)
        assert await notifications.set_briefing(TARGET, True) == "city_required"
        assert await queue.enqueue_briefings() == 0
        await opt_in(pool, settings, session)
        assert await queue.enqueue_briefings() == 1
        initial = await pool.fetchval("SELECT id FROM outbound_events")
        assert await notifications.set_briefing(TARGET, False) == "disabled"
        assert await queue.cancel_stale_briefings() == 1
        assert await notifications.set_briefing(TARGET, True) == "enabled"
        assert await queue.enqueue_briefings() == 1
        assert await pool.fetchval("SELECT id FROM outbound_events") == initial
        lease = await queue.claim(uuid4())
        assert await queue.prepare_briefing(lease) is not None
        dispatch = await queue.authorize_briefing(lease, "Сводка на границе окна")
        assert dispatch.chat_id == CHAT
        clock.now = window.deadline + DAY + SECONDS
        assert await queue.enqueue_briefings() == 0
        clock.now = window.due + DAY
        assert await queue.enqueue_briefings() == 1
        leased = await queue.claim(uuid4())
        assert await queue.prepare_briefing(leased) is not None
        await notifications.observe(
            Destination(BOT, ACTOR, CHAT + 50), datetime.now(UTC) + SECONDS, 2
        )
        assert await queue.authorize_briefing(leased, "Старый адрес") is None
        clock.now = window.due + 2 * DAY
        assert await queue.enqueue_briefings() == 1
        await pool.execute("DELETE FROM notification_preferences WHERE bot_id=$1", BOT)
        assert await queue.cancel_stale_briefings() == 1
        assert await queue.claim(uuid4()) is None
