"""Локальное расписание и календарная неделя в заданной IANA-зоне."""

from collections.abc import Callable
from datetime import UTC, date, datetime, time, timedelta
from pathlib import Path
from typing import Annotated, Literal
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from anyio import to_thread
from pydantic import (
    AfterValidator,
    AwareDatetime,
    Field,
    StringConstraints,
    ValidationError,
    model_validator,
)

from app.briefing_time import day_bounds, first_on_or_after
from app.tool_contracts import ToolDataError, ToolModel

WEEK_URI = "schedule://current-week"
MAX_SCHEDULE_BYTES = 1_048_576


def _valid_date(value: str) -> str:
    date.fromisoformat(value)
    return value


Day = Annotated[
    str,
    StringConstraints(pattern=r"^[0-9]{4}-[0-9]{2}-[0-9]{2}$"),
    AfterValidator(_valid_date),
]
LocalTime = Annotated[str, StringConstraints(pattern=r"^(?:[01][0-9]|2[0-3]):[0-5][0-9]$")]
Label = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=200)]


class ScheduleQuery(ToolModel):
    date: Day


class Lesson(ToolModel, frozen=True):
    start: LocalTime
    end: LocalTime
    title: Label
    location: Label

    @model_validator(mode="after")
    def check_time_order(self) -> "Lesson":
        if self.end <= self.start:
            raise ValueError("Lesson end must follow the start")
        return self


class ScheduleDay(ToolModel):
    date: Day
    lessons: list[Lesson] = Field(max_length=32)

    @model_validator(mode="after")
    def check_duplicates(self) -> "ScheduleDay":
        if len(set(self.lessons)) != len(self.lessons):
            raise ValueError("Duplicate lessons")
        return self


class ScheduleDocument(ToolModel):
    source: Label
    days: list[ScheduleDay] = Field(max_length=3660)


class DailySchedule(ScheduleDay):
    status: Literal["ok"] = "ok"
    source: Label
    timezone: str


class LocalLesson(ToolModel, frozen=True):
    start: AwareDatetime
    end: AwareDatetime
    title: Label
    location: Label

    @model_validator(mode="after")
    def check_time_order(self) -> "LocalLesson":
        if self.end <= self.start:
            raise ValueError("Lesson end must follow the start")
        return self


class LocalDaySchedule(ToolModel):
    status: Literal["local_day"] = "local_day"
    date: Day
    source: Label
    timezone: str
    lessons: list[LocalLesson] = Field(max_length=128)


class WeeklySchedule(ToolModel):
    source: Label
    timezone: str
    days: list[ScheduleDay] = Field(min_length=7, max_length=7)

    @model_validator(mode="after")
    def check_week(self) -> "WeeklySchedule":
        try:
            ZoneInfo(self.timezone)
        except (ValueError, ZoneInfoNotFoundError):
            raise ValueError("Invalid schedule timezone") from None
        dates = [date.fromisoformat(day.date) for day in self.days]
        start = dates[0]
        if start.weekday() != 0 or any(
            day.toordinal() != start.toordinal() + offset for offset, day in enumerate(dates)
        ):
            raise ValueError("Expected seven consecutive dates starting Monday")
        return self


class Schedule:
    def __init__(
        self,
        path: Path,
        zone: ZoneInfo,
        clock: Callable[[], datetime] = lambda: datetime.now(UTC),
    ) -> None:
        self.path = path
        self.zone = zone
        self.clock = clock

    def _load(self) -> tuple[str, dict[str, list[Lesson]]]:
        try:
            if not self.path.is_file():
                raise ToolDataError("schedule_unavailable")
            with self.path.open("rb") as file:
                data = file.read(MAX_SCHEDULE_BYTES + 1)
        except OSError:
            raise ToolDataError("schedule_unavailable") from None
        if len(data) > MAX_SCHEDULE_BYTES:
            raise ToolDataError("schedule_invalid_data")
        try:
            document = ScheduleDocument.model_validate_json(data)
            days = {
                day.date: sorted(
                    day.lessons, key=lambda lesson: (lesson.start, lesson.end, lesson.title)
                )
                for day in document.days
            }
            if len(days) != len(document.days):
                raise ValueError("Duplicate days")
        except (ValidationError, ValueError):
            raise ToolDataError("schedule_invalid_data") from None
        return document.source, days

    async def on_date(self, query: ScheduleQuery) -> DailySchedule:
        source, days = await to_thread.run_sync(self._load)
        return DailySchedule(
            date=query.date, lessons=days.get(query.date, []), source=source, timezone=self.zone.key
        )

    async def local_day(self, day: date, zone: ZoneInfo) -> LocalDaySchedule:
        start, end = day_bounds(day, zone)
        source, days = await to_thread.run_sync(self._load)
        first = start.astimezone(self.zone).date() - timedelta(days=1)
        last = end.astimezone(self.zone).date() + timedelta(days=1)
        lessons = []
        for offset in range((last - first).days + 1):
            local = first + timedelta(days=offset)
            for lesson in days.get(local.isoformat(), ()):
                begins = first_on_or_after(
                    datetime.combine(local, time.fromisoformat(lesson.start)), self.zone
                )
                finishes = first_on_or_after(
                    datetime.combine(local, time.fromisoformat(lesson.end)), self.zone
                )
                if begins < end and start < finishes and begins < finishes:
                    lessons.append(
                        LocalLesson(
                            start=begins, end=finishes, title=lesson.title, location=lesson.location
                        )
                    )
        return LocalDaySchedule(
            date=day.isoformat(),
            timezone=zone.key,
            source=source,
            lessons=sorted(
                set(lessons), key=lambda item: (item.start, item.end, item.title, item.location)
            ),
        )

    async def current_week(self) -> WeeklySchedule:
        local_today = self.clock().astimezone(self.zone).date()
        monday = local_today - timedelta(days=local_today.weekday())
        source, days = await to_thread.run_sync(self._load)
        dates = [(monday + timedelta(days=offset)).isoformat() for offset in range(7)]
        return WeeklySchedule(
            source=source,
            timezone=self.zone.key,
            days=[ScheduleDay(date=day, lessons=days.get(day, [])) for day in dates],
        )
