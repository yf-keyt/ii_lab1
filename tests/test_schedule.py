import json
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import pytest
from pydantic import ValidationError

from app.config import ConfigError, ScheduleSettings
from app.schedule import MAX_SCHEDULE_BYTES, Schedule, ScheduleQuery
from app.tool_contracts import ToolDataError

LESSON = {"start": "12:00", "end": "13:30", "title": "Python", "location": "101"}
EARLY_LESSON = {**LESSON, "start": "09:00", "end": "10:30", "title": "Алгоритмы"}


def write_schedule(path: Path, days: list) -> Path:
    path.write_text(json.dumps({"source": "Фикстура", "days": days}), encoding="utf-8")
    return path


async def test_daily_schedule_sorts_lessons_and_distinguishes_empty_days(tmp_path):
    path = write_schedule(
        tmp_path / "schedule.json", [{"date": "2024-02-29", "lessons": [LESSON, EARLY_LESSON]}]
    )
    schedule = Schedule(path, ZoneInfo("Europe/Moscow"))
    daily = await schedule.on_date(ScheduleQuery(date="2024-02-29"))
    assert daily.model_dump() == {
        "status": "ok",
        "source": "Фикстура",
        "timezone": "Europe/Moscow",
        "date": "2024-02-29",
        "lessons": [EARLY_LESSON, LESSON],
    }
    assert (await schedule.on_date(ScheduleQuery(date="2024-03-01"))).lessons == []


@pytest.mark.parametrize(
    "value", ["2026-02-29", "2024-13-01", "2024-04-31", "2024-2-29", "20240229", "2024-02-29\n", 1]
)
def test_invalid_date(value):
    with pytest.raises(ValidationError):
        ScheduleQuery(date=value)


@pytest.mark.parametrize(
    "now,start,end",
    [
        ("2025-01-01T04:30:00Z", "2024-12-30", "2025-01-05"),
        ("2024-03-01T00:00:00Z", "2024-02-26", "2024-03-03"),
        ("2024-12-29T20:59:59Z", "2024-12-23", "2024-12-29"),
        ("2024-12-29T21:00:00Z", "2024-12-30", "2025-01-05"),
    ],
)
async def test_week_respects_zone_and_crosses_month_and_year(tmp_path, now, start, end):
    path = write_schedule(tmp_path / "schedule.json", [{"date": start, "lessons": [LESSON]}])
    schedule = Schedule(path, ZoneInfo("Europe/Moscow"), clock=lambda: datetime.fromisoformat(now))
    week = await schedule.current_week()
    assert week.timezone == "Europe/Moscow"
    assert week.source == "Фикстура"
    assert len(week.days) == 7
    assert week.days[0].date == start
    assert week.days[-1].date == end
    assert week.days[0].lessons[0].model_dump() == LESSON
    assert all(not day.lessons for day in week.days[1:])


@pytest.mark.parametrize(
    "days",
    [
        [{"date": "2026-02-29", "lessons": []}],
        [{"date": "2026-10-12", "lessons": [LESSON, LESSON]}],
        [{"date": "2026-10-12", "lessons": []}, {"date": "2026-10-12", "lessons": []}],
        [{"date": "2026-10-12", "lessons": [{**LESSON, "start": "25:00"}]}],
        [{"date": "2026-10-12", "lessons": [{**LESSON, "end": "12:00"}]}],
        [{"date": "2026-10-12", "lessons": [{**LESSON, "location": ""}]}],
        [{"date": "2026-10-12", "lessons": [{**LESSON, "title": 42}]}],
    ],
)
async def test_invalid_schedule_documents_are_not_empty_days(tmp_path, days):
    path = write_schedule(tmp_path / "schedule.json", days)
    with pytest.raises(ToolDataError, match="некорректны"):
        await Schedule(path, ZoneInfo("UTC")).on_date(ScheduleQuery(date="2026-10-12"))


async def test_schedule_missing_malformed_oversized_and_updated_source(tmp_path):
    path = tmp_path / "schedule.json"
    schedule = Schedule(path, ZoneInfo("UTC"))
    query = ScheduleQuery(date="2026-10-12")
    with pytest.raises(ToolDataError, match="недоступен"):
        await schedule.on_date(query)
    for data in (b"\xff", b"{" * (MAX_SCHEDULE_BYTES + 1)):
        path.write_bytes(data)
        with pytest.raises(ToolDataError, match="некорректны"):
            await schedule.on_date(query)
    write_schedule(path, [])
    assert (await schedule.on_date(query)).lessons == []
    write_schedule(path, [{"date": query.date, "lessons": [LESSON]}])
    assert len((await schedule.on_date(query)).lessons) == 1


def test_schedule_configuration():
    defaults = ScheduleSettings.load({})
    assert defaults.path.is_file()
    assert defaults.timezone.key == "Europe/Moscow"
    custom = ScheduleSettings.load({"SCHEDULE_PATH": "one.json", "SCHEDULE_TIMEZONE": "UTC"})
    assert custom.path == Path("one.json")
    assert custom.timezone.key == "UTC"
    with pytest.raises(ConfigError, match="SCHEDULE_TIMEZONE"):
        ScheduleSettings.load({"SCHEDULE_TIMEZONE": "PrivateValue/Invalid"})
