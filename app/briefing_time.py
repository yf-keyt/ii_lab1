"""Локальный день и окно отправки ежедневной сводки."""

from dataclasses import dataclass
from datetime import UTC, date, datetime, time, timedelta
from functools import lru_cache
from zoneinfo import ZoneInfo

from app.reminder_time import zone_for

SECOND = timedelta(seconds=1)


@dataclass(frozen=True)
class BriefingWindow:
    date: date
    timezone: str
    start: datetime
    end: datetime
    due: datetime
    deadline: datetime


def wall_instants(wall: datetime, zone: ZoneInfo) -> tuple[datetime, ...]:
    candidates = {wall.replace(tzinfo=zone, fold=fold).astimezone(UTC) for fold in (0, 1)}
    return tuple(
        sorted(
            instant
            for instant in candidates
            if instant.astimezone(zone).replace(tzinfo=None) == wall
        )
    )


def first_on_or_after(wall: datetime, zone: ZoneInfo) -> datetime:
    valid = wall_instants(wall, zone)
    if valid:
        return valid[0]
    round_trips = (
        wall.replace(tzinfo=zone, fold=fold).astimezone(UTC).astimezone(zone).replace(tzinfo=None)
        for fold in (0, 1)
    )
    upper = min(candidate for candidate in round_trips if candidate > wall)
    lo, hi = 0, (upper - wall) // SECOND
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if wall_instants(wall + mid * SECOND, zone):
            hi = mid
        else:
            lo = mid
    return wall_instants(wall + hi * SECOND, zone)[0]


def day_bounds(day: date, zone: ZoneInfo) -> tuple[datetime, datetime]:
    return (
        first_on_or_after(datetime.combine(day, time.min), zone),
        first_on_or_after(datetime.combine(day + timedelta(days=1), time.min), zone),
    )


@lru_cache(maxsize=256)
def briefing_window(day: date, timezone: str) -> BriefingWindow | None:
    zone = zone_for(timezone)
    start, end = day_bounds(day, zone)
    deadline_wall = datetime.combine(day, time(9))
    due = first_on_or_after(datetime.combine(day, time(8)), zone)
    if due.astimezone(zone).replace(tzinfo=None) > deadline_wall:
        return None
    deadline = first_on_or_after(deadline_wall, zone)
    if deadline.astimezone(zone).replace(tzinfo=None) > deadline_wall:
        deadline -= timedelta(microseconds=1)
    return BriefingWindow(day, timezone, start, end, due, min(deadline, due + timedelta(hours=1)))
