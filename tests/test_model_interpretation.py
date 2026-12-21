"""Protocol tests with genuine native tool calls and deterministic model responses."""

import json
from datetime import datetime
from unittest.mock import AsyncMock

import pytest
from test_llm import endpoint as endpoint
from test_llm import tool_call, tool_response

from app.clarifications import FollowUp
from app.config import Settings
from app.context import InputTooLong, field_cost, message_cost
from app.dialogue import Dialogue
from app.llm import Completion, LLMClient, LLMError, ToolCall, ToolCallCompletion, tool_options_for
from app.tool_contracts import ToolDataError
from app.understanding import (
    REMINDER,
    ReminderMeaning,
    check_answer,
    follow_up,
    interpret,
    reminder_time,
    validated_time,
)

NOW = datetime.fromisoformat("2026-10-12T09:00+03:00")


@pytest.mark.parametrize(
    "request_text,data,expected",
    [
        (
            "Напомни через полтора часа отправить отчёт",
            {"kind": "duration", "elapsed_seconds": 5400},
            "2026-10-12T10:30:00+03:00",
        ),
        (
            "Маякни завтра в шесть вечера про отчёт",
            {"kind": "local", "local_time": "2026-10-13T18:00"},
            "2026-10-13T18:00",
        ),
        (
            "In a quarter of an hour, ping me about the report",
            {"kind": "duration", "elapsed_seconds": 900},
            "2026-10-12T09:15:00+03:00",
        ),
    ],
)
async def test_real_native_boundary_and_no_local_vocabulary(request_text, data, expected):
    client = LLMClient(None, None)
    client.complete_with_tools = AsyncMock(
        return_value=ToolCallCompletion((ToolCall("r", "interpret_request", data),), None, {})
    )
    meaning = await interpret(client, 8192, ReminderMeaning, REMINDER, request=request_text)
    assert validated_time(meaning, "2026-10-13T18:00", NOW, "Europe/Moscow") == expected
    call = client.complete_with_tools.await_args
    assert request_text in call.args[0][-1]["content"]
    assert call.kwargs["force_tool"] == "interpret_request"
    assert len(call.args[2]) == 1


@pytest.mark.parametrize(
    "answer",
    [
        Completion("ok", {}, "stop"),
        ToolCallCompletion((), None, {}),
        ToolCallCompletion((ToolCall("1", "add_reminder", {}),), None, {}),
        ToolCallCompletion(
            (ToolCall("1", "interpret_request", {"kind": "duration", "elapsed_seconds": True}),),
            None,
            {},
        ),
        ToolCallCompletion(
            (ToolCall("1", "interpret_request", {"kind": "local", "owner_id": 42}),), None, {}
        ),
        ToolCallCompletion(
            (ToolCall("1", "interpret_request", {"kind": "duration", "elapsed_seconds": 0}),),
            None,
            {},
        ),
        ToolCallCompletion((ToolCall("1", "interpret_request", {"kind": "local"}),) * 2, None, {}),
    ],
)
async def test_nonconforming_or_privileged_output_is_rejected(answer):
    client = LLMClient(None, None)
    client.complete_with_tools = AsyncMock(return_value=answer)
    with pytest.raises(LLMError):
        await interpret(client, 8192, ReminderMeaning, REMINDER, request="test")


@pytest.mark.parametrize(
    "payload,code",
    [
        ({"kind": "missing_time"}, "time_missing"),
        ({"kind": "missing_subject"}, "subject_missing"),
        ({"kind": "reject"}, "invalid_arguments"),
        ({"kind": "conflict"}, "timezone_mismatch"),
        ({"kind": "local", "explicit_zone": "America/New_York"}, "timezone_mismatch"),
        ({"kind": "local", "local_time": "2026-10-13T18:01"}, "time_unclear"),
        (
            {"kind": "duration", "elapsed_seconds": 60, "local_time": "2026-10-13T18:00"},
            "time_unclear",
        ),
        ({"kind": "duration"}, "time_unclear"),
        ({"kind": "local"}, "time_unclear"),
        ({"kind": "local", "local_time": "2026-10-13T18:00+04:00"}, "timezone_mismatch"),
    ],
)
def test_bad_proposals_never_get_a_timestamp(payload, code):
    with pytest.raises(ToolDataError) as err:
        validated_time(ReminderMeaning(**payload), "2026-10-13T18:00", NOW, "Europe/Moscow")
    assert err.value.code == code


@pytest.mark.parametrize(
    "start,seconds,expected",
    [
        ("2026-03-29T00:30Z", 7200, "2026-03-29T04:30:00+02:00"),
        ("2026-10-25T00:30Z", 3600, "2026-10-25T02:30:00+01:00"),
        ("2026-12-31T22:50Z", 600, "2027-01-01T00:00:00+01:00"),
        ("2026-12-31T22:50Z", 5400, "2027-01-01T01:20:00+01:00"),
    ],
)
def test_duration_uses_utc(start, seconds, expected):
    meaning = ReminderMeaning(kind="duration", elapsed_seconds=seconds)
    assert (
        validated_time(meaning, expected, datetime.fromisoformat(start), "Europe/Berlin")
        == expected
    )


def test_model_cannot_supply_a_default_zone_or_disambiguate_by_guessing():
    value = "2027-10-31T02:30"
    meaning = ReminderMeaning(kind="local", local_time=value)
    for zone, code in [(None, "timezone_required"), ("Europe/Berlin", "ambiguous_local_time")]:
        with pytest.raises(ToolDataError) as e:
            validated_time(meaning, value + "+02:00", NOW, zone)
        assert e.value.code == code
    for offset in ("+01:00", "+02:00"):
        explicit = ReminderMeaning(kind="local", local_time=value + offset)
        assert validated_time(explicit, value, NOW, "Europe/Berlin") == value + offset


async def test_real_http_interpretation_cannot_request_a_write(endpoint):
    state, client = endpoint
    dialogue = Dialogue(client, client.settings)
    question = "Dame un toque dentro de media hora para comprar pan"
    state["body"] = tool_response(
        [tool_call('{"kind":"duration","elapsed_seconds":1800}', name="interpret_request")]
    )
    assert (
        await reminder_time(
            dialogue, question, "comprar pan", "2026-10-12T09:30", NOW, "Europe/Moscow"
        )
        == "2026-10-12T09:30:00+03:00"
    )
    payload = state["requests"][0][1]
    assert (
        payload["temperature"] == 0
        and payload["tool_choice"]["function"]["name"] == "interpret_request"
    )
    assert [t["function"]["name"] for t in payload["tools"]] == ["interpret_request"]
    assert json.loads(payload["messages"][-1]["content"]) == {
        "request": question,
        "reference": NOW.isoformat(),
        "profile": "Europe/Moscow",
        "proposed_subject": "comprar pan",
    }
    state["body"] = tool_response([tool_call("{}", name="add_reminder")])
    with pytest.raises(LLMError):
        await reminder_time(
            dialogue, question, "comprar pan", "2026-10-12T09:30", NOW, "Europe/Moscow"
        )


@pytest.fixture
def dialogue():
    return Dialogue(
        AsyncMock(spec=LLMClient), Settings(bot_token="synthetic", postgres_password="fake")
    )


async def test_long_draft_must_pass_review_in_full(dialogue):
    review = dialogue.client.structured_arguments
    review.side_effect = [{"kind": "ordinary"}, {"kind": "reject"}]
    draft = "А" * 4096 + "конец"
    result = await check_answer(dialogue, "Объясни", draft, NOW, None)
    assert result.kind == "reject" and review.await_count == 2
    pieces = []
    for call in review.await_args_list:
        messages, tool = call.args
        pieces.append(json.loads(messages[-1]["content"])["draft"])
        cost = message_cost(messages) + field_cost(tool_options_for((tool,), tool.name))
        assert cost <= dialogue.settings.history_max_tokens
    assert pieces[1].endswith("конец") and sum(map(len, pieces)) > len(draft)


async def test_no_truncation_or_unbounded_calls_for_oversized_input(dialogue):
    with pytest.raises(InputTooLong):
        await check_answer(dialogue, "запрос", "A" * 100000, NOW, None)
    with pytest.raises(InputTooLong):
        await follow_up(dialogue, FollowUp(1, "X" * 9000, "?", NOW), "завтра", NOW)
    dialogue.client.structured_arguments.assert_not_awaited()


@pytest.mark.parametrize(
    "data",
    [
        {"kind": "schedule", "date": "2026-02-29"},
        {"kind": "ordinary", "date": "2026-10-12"},
        {"kind": "wrong"},
    ],
)
async def test_invalid_review_cannot_recover_schedule(dialogue, data):
    dialogue.client.structured_arguments.return_value = data
    with pytest.raises(LLMError):
        await check_answer(dialogue, "Запрос", "Черновик", NOW, None)


def test_offset_requires_agreement_and_does_not_override_zone():
    value = "2026-10-13T16:30"
    explicit = ReminderMeaning(kind="local", local_time=value + "+05:30")
    assert validated_time(explicit, value + "+05:30", NOW, None) == value + "+05:30"
    with pytest.raises(ToolDataError, match="/timezone"):
        validated_time(explicit, value, NOW, None)
    with pytest.raises(ToolDataError, match="Смещение"):
        validated_time(
            ReminderMeaning(kind="local", local_time=value), value + "+05:30", NOW, "Europe/Moscow"
        )


@pytest.mark.parametrize(
    "subject,accepted",
    [("изучить\nпроект", True), ("проект", True), ("про", False), ("исправить проект", False)],
)
async def test_verbatim_subject_can_span_multiple_lines(dialogue, subject, accepted):
    dialogue.client.structured_arguments.return_value = {
        "kind": "duration",
        "elapsed_seconds": 3600,
    }
    proposal = reminder_time(
        dialogue,
        "Пора изучить\nпроект через час",
        subject,
        "2026-10-12T10:00",
        NOW,
        "Europe/Moscow",
    )
    if accepted:
        assert await proposal == "2026-10-12T10:00:00+03:00"
    else:
        with pytest.raises(ToolDataError) as err:
            await proposal
        assert err.value.code == "subject_missing"
