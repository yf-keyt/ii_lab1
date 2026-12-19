"""Calendar evidence for schedule reads and reminder proposals."""

import re
from datetime import UTC, date, datetime, time, timedelta

from app.reminder_time import normalize_time, parse_time, zone_for
from app.tool_contracts import ToolDataError

_DAY = {
    "позавчера": -2,
    "вчера": -1,
    "сегодня": 0,
    "завтра": 1,
    "послезавтра": 2,
    "today": 0,
    "tomorrow": 1,
    "yesterday": -1,
}
_MONTH = (
    "января",
    "февраля",
    "марта",
    "апреля",
    "мая",
    "июня",
    "июля",
    "августа",
    "сентября",
    "октября",
    "ноября",
    "декабря",
)
_NUMBERS = {
    "один": 1,
    "одну": 1,
    "два": 2,
    "две": 2,
    "три": 3,
    "четыре": 4,
    "пять": 5,
    "шесть": 6,
    "семь": 7,
    "восемь": 8,
    "девять": 9,
    "десять": 10,
}
_WEEK = {
    "понедельник": 0,
    "вторник": 1,
    "среда": 2,
    "среду": 2,
    "четверг": 3,
    "пятница": 4,
    "пятницу": 4,
    "суббота": 5,
    "субботу": 5,
    "воскресенье": 6,
}
_INTERVAL = re.compile(
    r"\b(?:через|in)\s+(?:"
    r"(?P<half>полчаса)|"
    r"(?:(?P<count>\d{1,5}|[а-я]+)\s+)?"
    r"(?P<unit>час(?:а|ов)?|ч|минут(?:у|ы)?|мин|hours?|minutes?)"
    r"(?:\s+(?:и\s+)?(?P<extra>\d{1,2})\s+(?:минут(?:у|ы)?|мин|minutes?))?"
    r")\b"
)
_CLOCK = re.compile(
    r"(?<![\d:+-])(\d{1,2}):(\d{2})(?::(\d{2}))?(?![\d:])"
    r"|\b(?:в|на|at)\s+(\d{1,2})\b(?![:.]|\s+(?:" + "|".join(_MONTH) + r")\b)"
    r"|\b(полдень|полночь)\b"
)
_DATE = re.compile(r"(?<!\d)(\d{4}-\d{2}-\d{2})(?!\d)")
_DOTTED = re.compile(r"\b(\d{1,2})\.(\d{1,2})\.(\d{4})\b")
_NAMED = re.compile(r"\b(\d{1,2})\s+(" + "|".join(_MONTH) + r")(?:\s+(\d{4}))?\b")


def relative_days(text: str, today: date) -> list[date]:
    days = []
    for word in re.findall(r"\w+", text.casefold()):
        if word in _DAY:
            days.append(today + timedelta(days=_DAY[word]))
        elif word in _WEEK:
            days.append(today + timedelta(days=(_WEEK[word] - today.weekday()) % 7 or 7))
    return days


def schedule_hint(text: str, today: date) -> date | None:
    """Only hint one relative day, never resolve a bare or qualified weekday by guess."""
    value = text.casefold()
    words = re.findall(r"\w+", value)
    if any(c.isdecimal() for c in value) or any(
        word in {"или", "кроме", "не", "через", "до", "после", "каждый", "каждую", "каждое"}
        or word.startswith(("недел", "месяц"))
        for word in words
    ):
        return None
    for i, word in enumerate(words):
        if word in _WEEK and (
            i == 0 or words[i - 1] not in {"ближайший", "ближайшую", "ближайшее"}
        ):
            return None
    days = relative_days(value, today)
    return days[0] if len(days) == 1 else None


def calendar_days(text: str, today: date) -> set[date]:
    text = text.casefold()
    days = set(relative_days(text, today))
    days.update(date.fromisoformat(d) for d in _DATE.findall(text))
    days.update(date(int(y), int(m), int(d)) for d, m, y in _DOTTED.findall(text))
    for day, month, year in _NAMED.findall(text):
        days.add(date(int(year) if year else today.year, _MONTH.index(month) + 1, int(day)))
    return days


def _day(text: str, today: date) -> date | None:
    days = calendar_days(text, today)
    if len(days) > 1:
        raise ToolDataError("time_unclear")
    return next(iter(days), None)


def _clock(text: str) -> time:
    matches = _CLOCK.findall(text)
    if not matches:
        raise ToolDataError("time_missing")
    if len(matches) != 1:
        raise ToolDataError("time_unclear")
    hour, minute, seconds, whole_hour, named = matches[0]
    if named:
        return time(12 if named == "полдень" else 0)
    return time(int(whole_hour or hour), int(minute or 0), int(seconds or 0))


def _delay(text: str) -> timedelta | None:
    matches = list(_INTERVAL.finditer(text))
    if not matches:
        return None
    if len(matches) != 1:
        raise ToolDataError("time_unclear")
    match = matches[0]
    if match["half"]:
        return timedelta(minutes=30)
    count = match["count"]
    value = 1 if not count else int(count) if count.isdecimal() else _NUMBERS.get(count)
    minutes = match["unit"].startswith(("мин", "min"))
    extra = int(match["extra"] or 0)
    if not value or extra >= 60 or (minutes and match["extra"]):
        raise ToolDataError("time_unclear")
    return timedelta(minutes=value if minutes else 60 * value + extra)


def mentions_time(text: str) -> bool:
    value = text.casefold()
    return bool(_INTERVAL.search(value) or _CLOCK.search(value))


def time_evidence(original: str, reply: str, now: datetime) -> str:
    """A complete correction replaces the earlier timestamp, never the task text."""
    value = reply.casefold()
    try:
        if _INTERVAL.search(value) or (_CLOCK.search(value) and _day(value, now.date())):
            return reply
    except (ValueError, OverflowError):
        raise ToolDataError("time_unclear") from None
    return f"{original}\n{reply}"


def checked_time(request: str, proposed: str, now: datetime, zone: str | None) -> str:
    """Verify local wall time, or compute an elapsed duration on the UTC timeline."""
    text = request.casefold()
    local = parse_time(proposed)
    try:
        location = zone_for(zone) if zone else local.tzinfo
        today = now.astimezone(location or UTC).date()
        day = _day(text, today)
        delay = _delay(text)
        if delay is not None:
            if _CLOCK.search(text) or day is not None:
                raise ToolDataError("time_unclear")
            if zone is None:
                raise ToolDataError("timezone_required")
            instant = now.astimezone(UTC) + delay
            return instant.astimezone(location).isoformat()

        if day is not None and day < today:
            raise ToolDataError("reminder_past")
        clock = _clock(text)
        instant, _ = normalize_time(proposed, zone)
        if local.date() != (day or today) or local.time() != clock:
            raise ToolDataError("time_unclear")
        if instant <= now:
            raise ToolDataError("reminder_past")
        return proposed
    except (ValueError, OverflowError):
        raise ToolDataError("time_unclear") from None
