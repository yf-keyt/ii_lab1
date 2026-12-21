from datetime import datetime

import pytest

from app.request_time import checked_time, continuation_time, relative_days, time_evidence
from app.tool_contracts import ToolDataError

NOW = datetime.fromisoformat("2026-10-12T06:00:00Z")


@pytest.mark.parametrize(
    "label,zone",
    [
        ("UTC−03:30", "America/St_Johns"),
        ("UTC+24:00", "UTC"),
        ("UTC+03:60", "Europe/Moscow"),
        ("UTC+03:123", "Europe/Moscow"),
        ("МСК+2", "Europe/Moscow"),
        ("по Екатеринбургу", "Europe/Moscow"),
        ("по Екб", "Europe/Moscow"),
        ("в часовом поясе Токио", "Europe/Moscow"),
        ("время Лондона", "Europe/Moscow"),
        ("GMT", "Europe/Berlin"),
        ("America/New_York", "America/Chicago"),
    ],
)
def test_unverified_zone_or_invalid_offset(label, zone):
    with pytest.raises(ToolDataError) as error:
        checked_time(f"Напомни завтра в 18:00 {label}", "2026-10-13T18:00", NOW, zone)
    assert error.value.code == "timezone_mismatch"


@pytest.mark.parametrize(
    "label,zone",
    [
        ("UTC−02:30", "America/St_Johns"),
        ("Etc/GMT+5", "Etc/GMT+5"),
        ("GMT", "UTC"),
        ("по Екатеринбургу", "Asia/Yekaterinburg"),
        ("по Екб", "Asia/Yekaterinburg"),
        ("по времени Екатеринбурга", "Asia/Yekaterinburg"),
        ("UTC+05:45", "Asia/Kathmandu"),
    ],
)
def test_explicit_zone_is_checked_at_requested_instant(label, zone):
    when = "2026-10-13T18:00"
    assert checked_time(f"Напомни завтра в 18:00 {label}", when, NOW, zone) == when


def test_clarification_keeps_original_day_unless_reply_replaces_it():
    first = datetime.fromisoformat("2026-12-31T23:59+03:00")
    second = datetime.fromisoformat("2027-01-01T00:01+03:00")
    original = "Напомни завтра в 18:00 по Екатеринбургу"
    assert continuation_time(original, "в 16:00", first, second) == first
    assert continuation_time(original, "послезавтра в 16:00", first, second) == second
    assert continuation_time(original, "через час", first, second) == second
    assert continuation_time("Напомни", "в 16:00", first, second) == second
    assert continuation_time("Напомни через час", "отправить отчёт", first, second) == first
    evidence = time_evidence(original, "в 16:00", first)
    when = "2027-01-01T16:00"
    assert checked_time(evidence, when, first, "Europe/Moscow") == when
    assert time_evidence(original, "завтра в 19:00", second) == "завтра в 19:00"
    with pytest.raises(ToolDataError):
        time_evidence("Напомни сегодня или завтра в 18:00", "в 16:00", first)


def test_offset_for_elapsed_time_is_checked_after_dst_transition():
    start = datetime.fromisoformat("2026-03-29T00:30Z")
    proposed = "2026-03-29T03:30"
    assert checked_time("Через час UTC+2", proposed, start, "Europe/Berlin").endswith("+02:00")
    with pytest.raises(ToolDataError):
        checked_time("Через час UTC+1", proposed, start, "Europe/Berlin")


@pytest.mark.parametrize(
    "request_text,proposed",
    [
        ("Напомни завтра в 18:30 отправить отчёт", "2026-10-13T18:30"),
        ("Напомни 15 октября в 09:00 проверить расписание", "2026-10-15T09:00"),
        ("Напомни вечером проверить отчёт\nВ 19:00", "2026-10-12T19:00"),
        ("Напомни на 15 октября в 09:00 проверить расписание", "2026-10-15T09:00"),
        ("Напомни 2026-10-12T19:00:01+03:00", "2026-10-12T19:00:01+03:00"),
        ("Напомни в полдень", "2026-10-12T12:00"),
        ("Напомни в 19", "2026-10-12T19:00"),
        ("Напомни 25.10.2026 в 13:15", "2026-10-25T13:15"),
        ("Напомни в ближайшую пятницу в 10:00", "2026-10-16T10:00"),
    ],
)
def test_local_time_evidence(request_text, proposed):
    assert checked_time(request_text, proposed, NOW, "Europe/Moscow") == proposed


@pytest.mark.parametrize(
    "text,proposed,code",
    [
        ("Напомни завтра в 13:30", "2090-10-13T13:30", "time_unclear"),
        ("Напомни завтра в 13:30", "2026-10-13T14:30", "time_unclear"),
        ("Напомни на 15 октября", "2026-10-12T15:00", "time_missing"),
        ("Напомни в пятницу в 11:00", "2026-10-12T11:00", "time_unclear"),
        ("Напомни в 11:00 и 18:00", "2026-10-12T11:00", "time_unclear"),
        ("Напомни сегодня и завтра в 11:00", "2026-10-12T11:00", "time_unclear"),
        ("Напомни в 25:00", "2026-10-12T11:00", "time_unclear"),
        ("Напомни в 09:00", "2026-10-12T09:00", "reminder_past"),
        ("Напомни через 0 минут", "2026-10-12T11:00", "time_unclear"),
        ("Напомни через час в 19:00", "2026-10-12T19:00", "time_unclear"),
        ("Напомни через час 15 октября", "2026-10-12T19:00", "time_unclear"),
        ("Напомни через два часа", "garbage timestamp", "invalid_arguments"),
        ("Напомни через полчаса или через час", "2026-10-12T19:00", "time_unclear"),
        ("Напомни в 2026-10-20T12:00", "2026-10-20T12:00+02:00", "timezone_mismatch"),
    ],
)
def test_no_guessing(text, proposed, code):
    with pytest.raises(ToolDataError) as err:
        checked_time(text, proposed, NOW, "Europe/Moscow")
    assert err.value.code == code


@pytest.mark.parametrize(
    "start,interval,expected",
    [
        ("2026-03-29T00:30:00Z", "через два часа", "2026-03-29T04:30:00+02:00"),
        ("2026-10-25T00:30:00Z", "через час", "2026-10-25T02:30:00+01:00"),
        ("2026-12-31T22:50:00Z", "через 10 минут", "2027-01-01T00:00:00+01:00"),
        ("2026-12-31T22:50:00Z", "через 1 час 30 минут", "2027-01-01T01:20:00+01:00"),
        ("2026-12-31T22:50:00Z", "через полчаса", "2027-01-01T00:20:00+01:00"),
    ],
)
def test_elapsed_utc_across_boundaries(start, interval, expected):
    assert (
        checked_time(
            "Напомни " + interval,
            "2026-10-12T12:00",
            datetime.fromisoformat(start),
            "Europe/Berlin",
        )
        == expected
    )


@pytest.mark.parametrize(
    "when,zone,reason",
    [
        ("2027-03-28T02:30", "Europe/Berlin", "nonexistent_local_time"),
        ("2027-10-31T02:30", "Europe/Berlin", "ambiguous_local_time"),
        ("2027-10-31T02:30", None, "timezone_required"),
    ],
)
def test_require_zone_and_unambiguous_wall_time(when, zone, reason):
    with pytest.raises(ToolDataError) as exc:
        checked_time("Напомни " + when, when, NOW, zone)
    assert exc.value.code == reason


def test_boundaries_and_explicit_offset_without_configured_zone():
    future = "2026-12-31T23:10:00+04:00"
    assert checked_time("Напомни " + future, future, NOW, None) == future
    today = datetime(2026, 12, 31).date()
    assert [d.isoformat() for d in relative_days("сегодня и завтра", today)] == [
        "2026-12-31",
        "2027-01-01",
    ]
    with pytest.raises(ToolDataError, match="часовой пояс"):
        checked_time("Через час напомни", future, NOW, None)
