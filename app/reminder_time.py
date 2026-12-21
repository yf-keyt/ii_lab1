"""Нормализация времени пользователя до сохранения предложения."""

from datetime import UTC, datetime, timedelta, timezone
from typing import Annotated, Literal
from uuid import UUID
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from pydantic import AfterValidator, AwareDatetime, StringConstraints

from app.tool_contracts import ToolDataError, ToolModel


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
    # Accept only canonical extended ISO dates with a clock and optional offset.
    moment = datetime.fromisoformat(value)
    normalized = value.replace(" ", "T").replace("Z", "+00:00")
    if "." in normalized:
        before, _, suffix = normalized.partition(".")
        digits = suffix
        if moment.tzinfo is not None:
            digits = suffix[:-6]
        if not (1 <= len(digits) <= 6 and digits.isascii() and digits.isdigit()):
            raise ValueError("Invalid fraction")
        normalized = before + "." + digits.ljust(6, "0") + suffix[len(digits) :]
        if normalized != moment.isoformat(timespec="microseconds"):
            raise ValueError("Invalid ISO date/time")
    elif normalized not in (
        moment.isoformat(timespec="minutes"),
        moment.isoformat(timespec="seconds"),
    ):
        raise ValueError("Invalid ISO date/time")
    return moment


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


def wall_instants(wall: datetime, zone: ZoneInfo) -> tuple[datetime, ...]:
    """Zero valid UTC instants for a gap, two for a fold, one otherwise."""
    candidates = {wall.replace(tzinfo=zone, fold=fold).astimezone(UTC) for fold in (0, 1)}
    return tuple(
        sorted(
            instant
            for instant in candidates
            if instant.astimezone(zone).replace(tzinfo=None) == wall
        )
    )


def normalize_time(value: str, zone_name: str | None) -> tuple[datetime, str]:
    try:
        moment = parse_time(value)
        zone = zone_for(zone_name) if zone_name else None
        if not zone:
            if moment.tzinfo is None:
                raise ToolDataError("timezone_required")
            return moment.astimezone(UTC), "UTC" + moment.isoformat()[-6:]
        candidates = wall_instants(moment.replace(tzinfo=None), zone)
        if not candidates:
            raise ToolDataError("nonexistent_local_time")
        if moment.tzinfo is not None:
            instant = moment.astimezone(UTC)
            if instant not in candidates:
                raise ToolDataError("timezone_mismatch")
            return instant, zone.key
        if len(candidates) != 1:
            raise ToolDataError("ambiguous_local_time")
        return candidates[0], zone.key
    except (ValueError, OverflowError):
        raise ToolDataError("invalid_arguments") from None


def local_label(moment: datetime, zone: str) -> str:
    if zone.startswith(("UTC+", "UTC-")):
        sign = 1 if zone[3] == "+" else -1
        local_zone = timezone(sign * timedelta(hours=int(zone[4:6]), minutes=int(zone[7:9])))
    else:
        local_zone = zone_for(zone)
    return f"{moment.astimezone(local_zone).isoformat(sep=' ')} ({zone})"
