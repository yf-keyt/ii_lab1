"""Нормализация времени пользователя до сохранения предложения."""

import re
from datetime import UTC, datetime, timedelta, timezone
from typing import Annotated, Literal
from uuid import UUID
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from pydantic import AfterValidator, AwareDatetime, StringConstraints

from app.tool_contracts import ToolDataError, ToolModel

ISO_MOMENT = re.compile(
    r"[0-9]{4}-[0-9]{2}-[0-9]{2}[T ][0-9]{2}:[0-9]{2}"
    r"(?::[0-9]{2}(?:\.[0-9]{1,6})?)?(?:Z|[+-](?:[01][0-9]|2[0-3]):[0-5][0-9])?"
)


def _valid_text(text: str) -> str:
    text.encode("utf-8")
    if any(not (char.isprintable() or char in "\n\t") for char in text):
        raise ValueError("Invalid character")
    return text


ReminderText = Annotated[
    str,
    StringConstraints(strip_whitespace=True, min_length=1, max_length=500),
    AfterValidator(_valid_text),
]


def zone_for(name: str) -> ZoneInfo:
    if name in {"localtime", "posixrules"} or name.startswith(("posix/", "right/")):
        raise ToolDataError("invalid_timezone")
    try:
        if len(name) > 128:
            raise ValueError
        return ZoneInfo(name)
    except (ValueError, ZoneInfoNotFoundError):
        raise ToolDataError("invalid_timezone") from None


def _parse_time(value: str) -> datetime:
    if not ISO_MOMENT.fullmatch(value) or value.endswith("-00:00"):
        raise ValueError("Invalid ISO date/time")
    return datetime.fromisoformat(value)


def parse_time(value: str) -> datetime:
    try:
        return _parse_time(value)
    except ValueError:
        raise ToolDataError("invalid_arguments") from None


def _aware_iso(value: str) -> str:
    moment = _parse_time(value)
    if moment.utcoffset() is None:
        raise ValueError("Offset is required")
    try:
        return moment.astimezone(UTC).isoformat()
    except OverflowError:
        raise ValueError("Date/time out of range") from None


class ReminderQuery(ToolModel):
    text: ReminderText
    remind_at: Annotated[str, AfterValidator(_aware_iso)]


class ReminderReceipt(ToolModel):
    status: Literal["ok"] = "ok"
    reminder_id: UUID
    remind_at: AwareDatetime
    timezone: str
    created: bool


def normalize_time(value: str, zone_name: str | None) -> tuple[datetime, str]:
    try:
        moment = parse_time(value)
        zone = zone_for(zone_name) if zone_name else None
        offset = moment.utcoffset()
        if offset is not None:
            instant = moment.astimezone(UTC)
            if zone and instant.astimezone(zone).utcoffset() != offset:
                raise ToolDataError("timezone_mismatch")
            return instant, zone.key if zone else "UTC" + moment.isoformat()[-6:]
        if not zone:
            raise ToolDataError("timezone_required")
        candidates = set()
        for fold in (0, 1):
            candidate = moment.replace(tzinfo=zone, fold=fold).astimezone(UTC)
            if candidate.astimezone(zone).replace(tzinfo=None) == moment:
                candidates.add(candidate)
        if len(candidates) != 1:
            raise ToolDataError("ambiguous_local_time")
        return candidates.pop(), zone.key
    except (ValueError, OverflowError):
        raise ToolDataError("invalid_arguments") from None


def local_label(moment: datetime, zone: str) -> str:
    if zone.startswith(("UTC+", "UTC-")):
        sign = 1 if zone[3] == "+" else -1
        local_zone = timezone(sign * timedelta(hours=int(zone[4:6]), minutes=int(zone[7:9])))
    else:
        local_zone = zone_for(zone)
    return f"{moment.astimezone(local_zone).isoformat(sep=' ')} ({zone})"
