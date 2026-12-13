import asyncio
from datetime import UTC, date, datetime, timedelta
from unittest.mock import AsyncMock
from zoneinfo import ZoneInfo

import pytest
from mcp import StdioServerParameters, types

from app import briefing
from app.access_policy import Access, Component, Intent
from app.agent_mcp import MCPTools, ReadCall
from app.briefing import DailyBriefing
from app.briefing_time import briefing_window, day_bounds, first_on_or_after
from app.materials import load_corpus
from app.outbound import BriefingSeed
from app.schedule import LocalDaySchedule, LocalLesson
from app.specialists import KnowledgeSpecialist, ScheduleSpecialist
from app.tool_contracts import ToolDataError
from app.weather import ConfirmedPlace


def test_local_window_inclusive_and_calendar_day_uses_two_midnights():
    day = date(2026, 12, 14)
    window = briefing_window(day, "Asia/Tokyo")
    assert window.start == datetime(2026, 12, 13, 15, tzinfo=UTC)
    assert window.end == datetime(2026, 12, 14, 15, tzinfo=UTC)
    assert window.due == datetime(2026, 12, 13, 23, tzinfo=UTC)
    assert window.deadline == datetime(2026, 12, 14, 0, tzinfo=UTC)
    east = ZoneInfo("America/New_York")
    short = day_bounds(date(2026, 3, 8), east)
    long = day_bounds(date(2026, 11, 1), east)
    assert short[1] - short[0] == timedelta(hours=23)
    assert long[1] - long[0] == timedelta(hours=25)
    assert first_on_or_after(datetime(2026, 3, 8, 2, 45), east).astimezone(east).hour == 3


def test_repeated_morning_chooses_first_and_skipped_date_has_no_window():
    repeated = briefing_window(date(1969, 9, 30), "Pacific/Kwajalein")
    assert repeated.due == datetime(1969, 9, 29, 21, tzinfo=UTC)
    assert repeated.deadline - repeated.due == timedelta(hours=1)
    assert briefing_window(date(2011, 12, 30), "Pacific/Apia") is None


def seed() -> BriefingSeed:
    window = briefing_window(date(2026, 12, 14), "Asia/Tokyo")
    return BriefingSeed(
        100, 41, ConfirmedPlace(id=12, label="Город", latitude=20, longitude=30), window, window.due
    )


async def test_partial_report_keeps_reminders_and_distinguishes_timeout_error_and_empty(
    monkeypatch,
):
    job = seed()
    pool, mcp = AsyncMock(), AsyncMock(spec=MCPTools)
    schedule = AsyncMock(spec=ScheduleSpecialist)
    schedule.briefing_day.side_effect = ToolDataError("schedule_unavailable")
    knowledge = AsyncMock(spec=KnowledgeSpecialist)
    knowledge.briefing_focus.return_value = None
    pool.fetch.return_value = [{"text": "Подтверждённое напоминание", "remind_at": job.window.due}]
    monkeypatch.setattr(briefing, "SOURCE_TIMEOUT", 0.02)

    async def weather_timeout(*_, **_options):
        await asyncio.sleep(1)

    mcp.read.side_effect = weather_timeout
    text = await DailyBriefing(pool, mcp, schedule, knowledge).build(job)
    assert "Расписание недоступно" in text and "Занятий нет" not in text
    assert "Погода недоступна. Истёк лимит ожидания" in text
    assert "Учебные материалы недоступны. Данных нет" in text
    assert "08:00 Подтверждённое напоминание" in text
    assert "Подготовлено в 08:00 +0900 (Asia/Tokyo)" in text
    schedule.briefing_day.assert_awaited_once()
    knowledge.briefing_focus.assert_awaited_once_with(None, job.window.date)
    mcp.read.assert_awaited_once()
    pool.fetch.assert_awaited_once()


async def test_empty_sections_and_bounded_text_preserve_verifiable_link():
    job = seed()
    pool, mcp = AsyncMock(), AsyncMock(spec=MCPTools)
    schedule = AsyncMock(spec=ScheduleSpecialist)
    schedule.briefing_day.return_value = LocalDaySchedule(
        date=job.window.date.isoformat(),
        source="Фикстура",
        timezone=job.window.timezone,
        lessons=[],
    )
    knowledge = AsyncMock(spec=KnowledgeSpecialist)
    material = load_corpus().references[0]
    knowledge.briefing_focus.return_value = material
    pool.fetch.return_value = []
    mcp.read.side_effect = TypeError("secret upstream data")
    service = DailyBriefing(pool, mcp, schedule, knowledge)
    empty = await service.build(job)
    assert "Занятий нет. Источник: Фикстура." in empty
    assert "На этот день напоминаний нет." in empty
    assert material.source in empty
    assert "secret upstream data" not in empty

    schedule.briefing_day.return_value.lessons = [
        LocalLesson(
            start=job.window.due + timedelta(minutes=index),
            end=job.window.end,
            title="🎓" * 200,
            location="🏫" * 200,
        )
        for index in range(10)
    ]
    pool.fetch.return_value = [{"text": "🔔" * 500, "remind_at": job.window.due}] * 7
    text = await service.build(job)
    assert len(text.encode("utf-16-le")) // 2 < 4096
    assert text.endswith(material.source)
    knowledge.briefing_focus.assert_awaited_with("🎓" * 200, job.window.date)


async def test_private_briefing_metadata_cannot_be_passed_by_user_scope():
    mcp = MCPTools(StdioServerParameters(command="unused"))
    with pytest.raises(ToolDataError, match="недоступна"):
        await mcp.read(
            (ReadCall("get_schedule", {"date": "2026-01-01"}, schedule_zone="UTC"),),
            access=Access(Component.SCHEDULE, Intent.USER_QUERY),
        )
    with pytest.raises(ToolDataError, match="недоступна"):
        await mcp.read(
            (ReadCall("get_weather", {"city": "x"}, confirmed_place=seed().place),),
            access=Access(Component.LIFESTYLE, Intent.USER_QUERY),
        )


async def test_schedule_specialist_rejects_non_overlapping_tool_results():
    job = seed()
    mcp = AsyncMock(spec=MCPTools)
    lesson = LocalLesson(
        start=job.window.end,
        end=job.window.end + timedelta(hours=1),
        title="Чужой день",
        location="Аудитория",
    )
    schedule = LocalDaySchedule(
        date=job.window.date.isoformat(),
        source="Фикстура",
        timezone=job.window.timezone,
        lessons=[lesson],
    )
    mcp.read.return_value = (
        types.CallToolResult(content=[], structuredContent=schedule.model_dump(mode="json")),
    )
    with pytest.raises(ToolDataError, match="некорректные данные"):
        await ScheduleSpecialist(mcp, None).briefing_day(job.window.date, job.window.timezone)
