import json
from datetime import datetime
from unittest.mock import AsyncMock

import pytest

from app.config import Settings
from app.dialogue import Dialogue
from app.llm import LLMClient
from app.tool_contracts import ToolDataError
from app.understanding import ReminderMeaning, reminder_time, validated_time


@pytest.fixture
def model():
    client = AsyncMock(spec=LLMClient)
    return Dialogue(client, Settings(bot_token="synthetic", postgres_password="fake"))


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
async def test_unverified_zone_or_invalid_offset(label, zone, model):
    model.client.structured_arguments.return_value = {"kind": "conflict"}
    text = f"Напомни завтра в 18:00 {label} дело"
    with pytest.raises(ToolDataError) as error:
        await reminder_time(model, text, "дело", "2026-10-13T18:00", NOW, zone)
    assert error.value.code == "timezone_mismatch"
    assert label in model.client.structured_arguments.call_args.args[0][-1]["content"]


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
async def test_explicit_zone_is_checked_at_requested_instant(label, zone, model):
    when = "2026-10-13T18:00"
    model.client.structured_arguments.return_value = {
        "kind": "local",
        "local_time": when,
        "explicit_zone": zone,
    }
    assert (
        await reminder_time(model, f"Напомни завтра в 18:00 {label} дело", "дело", when, NOW, zone)
        == when
    )
    assert label in model.client.structured_arguments.call_args.args[0][-1]["content"]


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
async def test_local_time_evidence(model, request_text, proposed):
    model.client.structured_arguments.return_value = {"kind": "local", "local_time": proposed}
    assert (
        await reminder_time(model, request_text + " дело", "дело", proposed, NOW, "Europe/Moscow")
        == proposed
    )
    assert (
        request_text
        in json.loads(model.client.structured_arguments.call_args.args[0][1]["content"])["request"]
    )


@pytest.mark.parametrize(
    "clock", ["2090-10-13T13:30", "2026-10-13T14:30", "2026-10-12T11:00", "2026-10-12T18:00"]
)
def test_disagreement_between_calls(clock):
    with pytest.raises(ToolDataError) as error:
        validated_time(
            ReminderMeaning(kind="local", local_time="2026-10-13T13:30"),
            clock,
            NOW,
            "Europe/Moscow",
        )
    assert error.value.code == "time_unclear"


@pytest.mark.parametrize(
    "when,code",
    [
        ("2026-10-12T09:00", "reminder_past"),
        ("2026-10-11T09:00", "reminder_past"),
        ("2026-10-12T25:00", "invalid_arguments"),
        ("2026-10-13T18:00+02:00", "timezone_mismatch"),
        ("2026-10-13T18:00+24:00", "invalid_arguments"),
        ("2026-10-12T19:00+03:60", "invalid_arguments"),
        ("2026-10-12T19:00+03:00:00", "invalid_arguments"),
        ("2026-10-12X19:00", "invalid_arguments"),
        ("20261012T19:00", "invalid_arguments"),
        ("2026-10-12T19:00:00.1234567", "invalid_arguments"),
        ("garbage timestamp", "invalid_arguments"),
    ],
)
def test_bad_clock(when, code):
    with pytest.raises(ToolDataError) as error:
        validated_time(ReminderMeaning(kind="local", local_time=when), when, NOW, "Europe/Moscow")
    assert error.value.code == code
