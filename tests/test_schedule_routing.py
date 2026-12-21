"""Offline recovery of schedule requests. No stored provider prose or network."""

from datetime import UTC, datetime

import pytest
from test_agent import OWNER, calls, schedule, text_reply
from test_agent import harness as harness

from app.context import field_cost, message_cost
from app.llm import Completion, LLMError, ToolCall, tool_options_for
from app.mcp_client import DiscoveryError

QUESTION = "Есть ли у меня пары в ближайшее воскресенье?"
PROSE = Completion("Наверное, пары начинаются в 23:59.", {}, "stop")
CLARIFY = text_reply("clarify", "Уточните дату.")
SUNDAY = ToolCall("sun", "get_schedule", {"date": "2026-10-18"})
LAYOUT = Completion('{"order":"original"}', {}, "stop")


@pytest.mark.parametrize("first", [PROSE, CLARIFY])
async def test_relative_schedule_can_still_be_selected_after_text(harness, first):
    agent, session = harness
    agent.dialogue.client.structured_arguments.return_value = {
        "kind": "schedule",
        "date": "2026-10-18",
    }
    llm = agent.dialogue.client.complete_with_tools
    llm.side_effect = [first, calls(SUNDAY), LAYOUT]
    result = schedule()
    result.structured_content.update(date="2026-10-18", lessons=[])
    agent.mcp.read.return_value = (result,)
    reply = await agent.respond(session, OWNER, QUESTION)
    initial, retry, layout = llm.await_args_list
    for call in (initial, retry):
        messages, _, offered = call.args
        assert messages[-1]["content"] == QUESTION
        if call == retry:
            assert "2026-10-18" in messages[0]["content"]
        assert "Europe/Moscow" in messages[0]["content"]
        assert message_cost(messages) + field_cost(tool_options_for(offered)) <= (
            agent.dialogue.settings.history_max_tokens
        )
    assert [t.name for t in retry.args[2]] == ["get_schedule"]
    assert not retry.kwargs.get("force_tool")
    assert first.text not in str(retry.args[0])
    assert layout.args[0][-1]["tool_call_id"] == "sun" and not layout.args[2]
    assert agent.mcp.read.await_count == 1
    assert agent.mcp.read.await_args.args[0][0].arguments == SUNDAY.arguments
    assert reply.decision.outcome == "ok" and not reply.clarification
    assert "Занятий нет" in reply.text and "23:59" not in reply.text
    agent.reminders.prepare_on.assert_not_awaited()


@pytest.mark.parametrize(
    "query,instant,expected",
    [
        ("Пары в ближайшее воскресенье?", (2026, 10, 17, 21), "2026-10-25"),
        ("Расписание на ближайшую среду", (2026, 12, 31, 22), "2027-01-06"),
        ("Расписание на ближайший четверг", (2024, 2, 28, 12), "2024-02-29"),
        ("Какие занятия завтра?", (2026, 12, 30, 21), "2027-01-01"),
    ],
)
async def test_group_calendar_precedes_first_choice(harness, query, instant, expected):
    agent, session = harness
    agent.dialogue.client.structured_arguments.return_value = {"dates": [expected]}
    agent.clock = lambda: datetime(*instant, tzinfo=UTC)
    session.connection.fetchrow.return_value["timezone"] = "America/New_York"
    llm = agent.dialogue.client.complete_with_tools
    llm.side_effect = [calls(ToolCall("s", "get_schedule", {"date": expected})), LAYOUT]
    result = schedule()
    result.structured_content["date"] = expected
    agent.mcp.read.return_value = (result,)
    reply = await agent.respond(session, OWNER, query)
    assert "Europe/Moscow" in llm.await_args_list[0].args[0][0]["content"]
    assert query in agent.dialogue.client.structured_arguments.await_args.args[0][-1]["content"]
    assert expected in reply.text and llm.await_count == 2


@pytest.mark.parametrize(
    "query",
    [
        "Пары когда?",
        "Расписание на завтра и послезавтра",
        "Пары в прошлое воскресенье?",
        "Пары в ближайшее воскресенье или 26 октября?",
        "Расписание на завтра или 2026-11-02?",
        "Какие пары и погода завтра?",
        "Напомни про пары завтра",
        "Переведи: есть ли пары в ближайшее воскресенье?",
    ],
)
async def test_no_second_choice_for_uncertain_or_unrelated_requests(harness, query):
    agent, session = harness
    llm = agent.dialogue.client.complete_with_tools
    llm.side_effect = [CLARIFY]
    await agent.respond(session, OWNER, query)
    assert llm.await_count == 1
    agent.mcp.read.assert_not_awaited()


@pytest.mark.parametrize(
    "second",
    [
        PROSE,
        CLARIFY,
        text_reply("respond", "Занятий нет."),
        calls(ToolCall("s", "get_schedule", {"date": "2026-02-30"})),
        calls(ToolCall("s", "get_schedule", {"date": "2026-10-19"})),
        calls(ToolCall("s", "get_schedule", {"date": "2026-10-18", "extra": 0})),
        calls(ToolCall("x", "add_reminder", {})),
        calls(ToolCall("w", "get_weather", {"city": "Казань"})),
        calls(SUNDAY, ToolCall("s", "get_schedule", SUNDAY.arguments)),
    ],
)
async def test_second_choice_is_bounded_and_fail_closed(harness, second):
    agent, session = harness
    agent.dialogue.client.structured_arguments.return_value = {
        "kind": "schedule",
        "date": "2026-10-18",
    }
    llm = agent.dialogue.client.complete_with_tools
    llm.side_effect = [CLARIFY, second]
    reply = await agent.respond(session, OWNER, QUESTION)
    assert reply.decision.outcome != "ok"
    assert "23:59" not in reply.text and "Занятий нет" not in reply.text
    assert llm.await_count == 2
    agent.mcp.read.assert_not_awaited()
    agent.reminders.prepare_on.assert_not_awaited()


async def test_no_second_choice_without_discovery(harness):
    agent, session = harness
    agent.dialogue.client.structured_arguments.return_value = {
        "kind": "schedule",
        "date": "2026-10-18",
    }
    agent.mcp.catalog.side_effect = DiscoveryError()
    llm = agent.dialogue.client.complete_with_tools
    llm.side_effect = [CLARIFY]
    reply = await agent.respond(session, OWNER, QUESTION)
    assert reply.decision.reason == "mcp_unavailable" and llm.await_count == 1
    agent.mcp.read.assert_not_awaited()


@pytest.mark.parametrize("kind", ["quota", "timeout", "invalid"])
async def test_no_retry_after_transport_failure(harness, kind):
    agent, session = harness
    agent.dialogue.client.structured_arguments.return_value = {
        "kind": "schedule",
        "date": "2026-10-18",
    }
    llm = agent.dialogue.client.complete_with_tools
    llm.side_effect = [PROSE, LLMError(kind)]
    with pytest.raises(LLMError, match=kind):
        await agent.respond(session, OWNER, QUESTION)
    assert llm.await_count == 2
    agent.mcp.read.assert_not_awaited()


async def test_retry_preserves_followup_and_rejects_mismatched_mcp_response(harness):
    agent, session = harness
    agent.dialogue.client.structured_arguments.side_effect = [
        {"action": "continue", "reference": "current"},
        {"kind": "schedule", "date": "2026-10-18"},
    ]
    session.connection.fetchrow.return_value.update(
        reference_at=agent.clock(),
        update_id=45,
        request="Есть ли пары?",
        question="За какую дату показать расписание?",
    )
    llm = agent.dialogue.client.complete_with_tools
    llm.side_effect = [PROSE, calls(SUNDAY)]
    agent.mcp.read.return_value = (schedule(),)
    reply = await agent.respond(session, OWNER, "В ближайшее воскресенье")
    messages = llm.await_args_list[1].args[0]
    assert [m["content"] for m in messages[1:]] == [
        "Есть ли пары?",
        "За какую дату показать расписание?",
        "В ближайшее воскресенье",
    ]
    assert reply.decision.reason == "mcp_invalid_result" and "Алгоритмы" not in reply.text
    assert llm.await_count == 2


async def test_first_quota_failure_is_terminal(harness):
    agent, session = harness
    llm = agent.dialogue.client.complete_with_tools
    llm.side_effect = [LLMError("quota")]
    with pytest.raises(LLMError, match="quota"):
        await agent.respond(session, OWNER, QUESTION)
    assert llm.await_count == 1
    agent.mcp.read.assert_not_awaited()
