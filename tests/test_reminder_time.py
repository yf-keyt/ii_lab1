from datetime import UTC, datetime

import pytest
from pydantic import ValidationError

from app.reminder_time import ReminderQuery, local_label, normalize_time, zone_for
from app.tool_contracts import ToolDataError


@pytest.mark.parametrize(
    "value,zone,expected,stored_zone",
    [
        ("2027-01-03T08:30", "Europe/Moscow", "2027-01-03T05:30+00:00", "Europe/Moscow"),
        ("2027-01-03 08:30+05:30", None, "2027-01-03T03:00+00:00", "UTC+05:30"),
        ("2027-01-03T08:30Z", None, "2027-01-03T08:30+00:00", "UTC+00:00"),
        (
            "2027-11-07T01:30-04:00",
            "America/New_York",
            "2027-11-07T05:30+00:00",
            "America/New_York",
        ),
        (
            "2027-11-07T01:30-05:00",
            "America/New_York",
            "2027-11-07T06:30+00:00",
            "America/New_York",
        ),
    ],
)
def test_time_normalization(value, zone, expected, stored_zone):
    assert normalize_time(value, zone) == (datetime.fromisoformat(expected), stored_zone)


@pytest.mark.parametrize(
    "value,zone,code",
    [
        ("2026-03-29T02:30", "Europe/Berlin", "nonexistent_local_time"),
        ("2026-10-25T02:30", "Europe/Berlin", "ambiguous_local_time"),
        ("2026-03-29T02:30+01:00", "Europe/Berlin", "nonexistent_local_time"),
        ("2026-03-29T02:30+02:00", "Europe/Berlin", "nonexistent_local_time"),
        ("2026-10-04T02:15", "Australia/Lord_Howe", "nonexistent_local_time"),
        ("2027-01-03T08:30+05:00", "Europe/Moscow", "timezone_mismatch"),
        ("2027-01-03T08:30", None, "timezone_required"),
        ("2027-02-29T08:30", "UTC", "invalid_arguments"),
        ("2027-01-03T08:30-00:00", None, "invalid_arguments"),
        ("2027-01-03T08:30+01:60", None, "invalid_arguments"),
        ("9999-12-31T23:59-01:00", None, "invalid_arguments"),
    ],
)
def test_time_errors(value, zone, code):
    with pytest.raises(ToolDataError) as error:
        normalize_time(value, zone)
    assert error.value.code == code


def test_dst_gap_needs_another_time_only_fold_needs_offset():
    with pytest.raises(ToolDataError, match="другое время") as gap:
        normalize_time("2027-03-28T02:30", "Europe/Berlin")
    assert "смещен" not in str(gap.value)
    with pytest.raises(ToolDataError, match="смещен") as fold:
        normalize_time("2027-10-31T02:30", "Europe/Berlin")
    assert "дважды" in str(fold.value)


@pytest.mark.parametrize("zone", ["GMT+3", "Mars/Olympus", "/etc/passwd", "localtime", "right/UTC"])
def test_invalid_or_environment_dependent_zones(zone):
    with pytest.raises(ToolDataError) as error:
        zone_for(zone)
    assert error.value.code == "invalid_timezone"


def test_preview_preserves_local_time_and_offset():
    instant = datetime(2027, 1, 1, 8, 30, tzinfo=UTC)
    assert local_label(instant, "UTC-03:30") == "2027-01-01 05:00:00-03:30 (UTC-03:30)"
    assert local_label(instant, "Europe/Moscow") == "2027-01-01 11:30:00+03:00 (Europe/Moscow)"


@pytest.mark.parametrize(
    "arguments",
    [
        {"text": " ", "remind_at": "2027-01-03T08:30Z"},
        {"text": "x" * 501, "remind_at": "2027-01-03T08:30Z"},
        {"text": "line\x00", "remind_at": "2027-01-03T08:30Z"},
        {"text": "text", "remind_at": "2027-01-03T08:30"},
        {"text": "text", "remind_at": "2027-01-03T08:30Z", "owner_id": 42},
    ],
)
def test_mcp_input_rejects_bad_text_time_and_owner(arguments):
    with pytest.raises(ValidationError):
        ReminderQuery.model_validate(arguments)


def test_mcp_input_accepts_trimmed_boundary_and_canonical_utc():
    query = ReminderQuery(text=" " + "x" * 500 + " ", remind_at="2027-01-03T08:30+03:00")
    assert len(query.text) == 500
    assert query.remind_at == "2027-01-03T05:30:00+00:00"
