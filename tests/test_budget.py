from dataclasses import replace
from unittest.mock import Mock

import pytest
from test_agent import OWNER, SCHEDULE, calls, text_reply
from test_agent import harness as harness

from app.context import Turn, build_context, estimate_tokens
from app.llm import Completion, ToolCall
from app.prompts import PROMPTS


@pytest.mark.parametrize("limit", [5000, 8192])
async def test_real_context_budget_includes_tools_and_keeps_tail(harness, limit):
    agent, session = harness
    agent.dialogue.settings = replace(agent.dialogue.settings, history_max_tokens=limit)
    session.history.return_value = [Turn("программа", "🧪код\n" * 4096 + "конец")]
    model = agent.dialogue.client.complete_with_tools
    model.return_value = text_reply("respond", "Ответ")
    await agent.respond(session, OWNER, "и?")
    messages, _, tools = model.await_args.args
    import json
    from dataclasses import asdict

    schemas = json.dumps([asdict(t) for t in tools], ensure_ascii=False, separators=(",", ":"))
    assert sum(estimate_tokens(m["content"]) for m in messages) + len(schemas.encode()) <= limit
    assert messages[-2]["content"].endswith("конец")
    assert "�" not in messages[-2]["content"]


async def test_long_optional_layout_skipped_without_losing_facts(harness):
    agent, _ = harness
    value = Mock()
    value.model_dump_json.return_value = "💡" * 2200
    facts = ["важный факт", "другой факт"]
    assert await agent._arrange_facts((SCHEDULE, SCHEDULE), (value, value), facts, 0.3) == facts
    agent.dialogue.client.complete_with_tools.assert_not_awaited()


async def test_recovery_never_reinjects_oversized_prose(harness):
    agent, session = harness
    model = agent.dialogue.client.complete_with_tools
    model.side_effect = [
        Completion("🧪" * 5000, {}, "stop"),
        calls(ToolCall("one", "return_text_decision", {"action": "respond", "message": "Ответ"})),
    ]
    reply = await agent.respond(session, OWNER, "Как это работает?")
    assert reply.text == "Ответ"
    messages = model.await_args.args[0]
    assert (
        sum(estimate_tokens(m["content"]) for m in messages)
        < agent.dialogue.settings.history_max_tokens
    )
    assert "Как это работает?" in str(messages)


@pytest.mark.parametrize("mode", list(PROMPTS))
def test_maximum_question_and_exact_boundary(mode):
    p = PROMPTS[mode]
    maximum = "🧪" * 4096
    from app.context import InputTooLong

    with pytest.raises(InputTooLong):
        build_context(p, [], maximum, 20, 5000)
    budget = estimate_tokens(p) + estimate_tokens(maximum)
    assert build_context(p, [], maximum, 20, budget)[-1]["content"] == maximum
    with pytest.raises(InputTooLong):
        build_context(p, [], maximum, 20, budget - 1)


def test_excerpt_of_two_long_roles_and_no_history():
    turn = Turn("начало" + "🛠" * 1000 + "конец", "def f():" + "я" * 4096 + "return 7")
    for remaining in [255, 256, 257, 1000]:
        messages = build_context("system", [turn], "?", 20, 71 + remaining)
        assert sum(estimate_tokens(m["content"]) for m in messages) <= 71 + remaining
        if remaining >= 256:
            assert messages[1]["content"].endswith("конец")
            assert messages[2]["content"].endswith("return 7")
        else:
            assert len(messages) == 2
    assert len(build_context("system", [turn], "?", 0, 8000)) == 2
