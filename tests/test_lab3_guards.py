from datetime import datetime
from uuid import uuid4

import pytest
from test_lab3_agent import OWNER, routed
from test_lab3_agent import harness as harness

from app.llm import Completion, ToolCall, ToolCallCompletion
from app.reminders import Proposal


def propose(text="проверить отчёт", when="2026-10-13T18:00"):
    return ToolCallCompletion(
        (ToolCall("r", "add_reminder", {"text": text, "remind_at": when}),), None, {}
    )


@pytest.mark.parametrize(
    "question",
    [
        "Есть ли пары завтра в 18:00?",
        "Не напоминай завтра в 18:00 проверить отчёт",
        "Переведи: напомни завтра в 18:00 проверить отчёт",
        "Напомни завтра проверить отчёт",
        "Напомни завтра в 19:00 проверить отчёт",
        "Напомни завтра в 18:00 купить цветы",
    ],
)
async def test_unjustified_reminder_never_creates_proposal(harness, question):
    agent, session, llm = harness
    llm.complete_with_tools.side_effect = [routed("schedule", "schedule"), propose()]
    agent.schedule.reminders.prepare_on.return_value = Proposal(
        uuid4(),
        "проверить отчёт",
        datetime.fromisoformat("2026-10-13T18:00+03:00"),
        "Europe/Moscow",
        "pending",
    )
    reply = await agent.respond(session, OWNER, question)
    agent.schedule.reminders.prepare_on.assert_not_awaited()
    agent.mcp.read.assert_not_awaited()
    assert not reply.proposal and reply.decision.outcome != "ok"


@pytest.mark.parametrize("target, reason", [("schedule", "schedule"), ("dialogue", "ordinary")])
async def test_no_fake_receipt_even_if_router_or_clarification_is_wrong(harness, target, reason):
    agent, session, llm = harness
    llm.complete_with_tools.side_effect = [
        routed(target, reason),
        Completion('{"action":"clarify","message":"Напоминание создано. ID 777"}', {}, "stop"),
    ]
    llm.complete.return_value = Completion("Напоминание создано. ID 777", {}, "stop")
    answer = await agent.respond(session, OWNER, "Напомни завтра проверить отчёт")
    assert "777" not in answer.text
    session.save_turn.assert_not_awaited()
    agent.schedule.reminders.prepare_on.assert_not_awaited()


@pytest.mark.parametrize("kind", ["unstructured", "direct", "clarify"])
async def test_group_day_and_safe_recovery_for_schedule(harness, kind):
    from test_agent import schedule

    agent, session, llm = harness
    session.connection.fetchrow.return_value["timezone"] = "America/New_York"
    agent.clock = lambda: datetime.fromisoformat("2026-10-11T22:00:00+00:00")
    selected = ToolCallCompletion(
        (ToolCall("sun", "get_schedule", {"date": "2026-10-18"}),), None, {}
    )
    first = {
        "unstructured": [Completion("Не знаю.", {}, "stop")],
        "direct": [],
        "clarify": [Completion('{"action":"clarify","message":"Когда?"}', {}, "stop")],
    }[kind]
    llm.complete_with_tools.side_effect = [
        routed("schedule", "schedule"),
        *first,
        selected,
        Completion('{"order":"original"}', {}, "stop"),
    ]
    value = schedule()
    value.structured_content.update(date="2026-10-18", lessons=[])
    agent.mcp.read.return_value = (value,)
    reply = await agent.respond(session, OWNER, "Есть ли пары в ближайшее воскресенье?")
    assert "2026-10-18" in reply.text and "Занятий нет" in reply.text
    for call in llm.complete_with_tools.await_args_list[1:-1]:
        assert "2026-10-18" in call.args[0][0]["content"]
    if first:
        retry = llm.complete_with_tools.await_args_list[2]
        assert [t.name for t in retry.args[2]] == ["get_schedule"]
    assert agent.mcp.read.await_count == 1
    agent.schedule.reminders.prepare_on.assert_not_awaited()


@pytest.mark.parametrize(
    "wrong",
    [
        propose(),
        Completion("Вообще пар нет.", {}, "stop"),
        ToolCallCompletion((ToolCall("s", "get_schedule", {"date": "2026-10-20"}),), None, {}),
    ],
)
async def test_no_write_or_invented_answer_on_second_attempt(harness, wrong):
    agent, session, llm = harness
    llm.complete_with_tools.side_effect = [
        routed("schedule", "schedule"),
        Completion("Когда?", {}, "stop"),
        wrong,
    ]
    reply = await agent.respond(session, OWNER, "Пары завтра?")
    assert "пар нет" not in reply.text and reply.decision.outcome != "ok"
    assert llm.complete_with_tools.await_count == 3
    agent.mcp.read.assert_not_awaited()
    agent.schedule.reminders.prepare_on.assert_not_awaited()


async def test_no_schedule_read_for_conflicting_question(harness):
    agent, session, llm = harness
    llm.complete_with_tools.side_effect = [
        routed("schedule", "schedule"),
        ToolCallCompletion((ToolCall("s", "get_schedule", {"date": "2026-10-13"}),), None, {}),
    ]
    reply = await agent.respond(session, OWNER, "Пары завтра и послезавтра?")
    assert reply.decision.outcome == "clarify"
    agent.mcp.read.assert_not_awaited()


async def test_no_foreign_zone_even_for_matching_day(harness):
    from test_agent import schedule

    agent, session, llm = harness
    llm.complete_with_tools.side_effect = [
        routed("schedule", "schedule"),
        ToolCallCompletion((ToolCall("s", "get_schedule", {"date": "2026-10-12"}),), None, {}),
    ]
    value = schedule()
    value.structured_content["timezone"] = "UTC"
    agent.mcp.read.return_value = (value,)
    reply = await agent.respond(session, OWNER, "Пары сегодня?")
    assert reply.decision.reason == "mcp_invalid_result" and "Алгоритмы" not in reply.text
    session.save_turn.assert_not_awaited()


async def test_refuse_fabricated_answer_when_followup_has_no_service_words(harness):
    agent, session, llm = harness
    llm.complete_with_tools.return_value = routed("dialogue", "ordinary")
    llm.complete.return_value = Completion("Напоминание создано. ID 777", {}, "stop")
    reply = await agent.respond(session, OWNER, "Получилось?")
    assert "777" not in reply.text
    session.save_turn.assert_not_awaited()


@pytest.mark.parametrize(
    "text,dates",
    [
        ("Пары сегодня и завтра?", ["2026-10-12", "2026-10-20"]),
        ("Пары 2026-10-14?", ["2026-10-15"]),
        ("Пары 29.02.2026?", ["2026-02-28"]),
        ("Пары 13 октября 2026?", ["2026-10-18"]),
        ("Пары 12 октября 2026 и 13 октября 2026?", ["2026-10-12", "2026-10-12"]),
    ],
)
async def test_dates_must_correspond_to_the_entire_request(harness, text, dates):
    agent, session, llm = harness
    calls = tuple(ToolCall(str(i), "get_schedule", {"date": day}) for i, day in enumerate(dates))
    llm.complete_with_tools.side_effect = [
        routed("schedule", "schedule"),
        ToolCallCompletion(calls, None, {}),
    ]
    reply = await agent.respond(session, OWNER, text)
    assert reply.decision.reason == "schedule_dates"
    agent.mcp.read.assert_not_awaited()


@pytest.mark.parametrize(
    "text,allowed",
    [
        ("Напомни не забыть про зачёт", True),
        ("Не надо создавать напоминание", False),
        ("Не нужно, напомни потом", False),
        ("Как напомнить о зачёте?", False),
        ("Приведи пример: напомни о зачёте", False),
        ("Поставь напоминание о зачёте", True),
        ("Напомни о зачёте. Отмена", False),
    ],
)
def test_reminder_intent(text, allowed):
    from app.routing import reminder_requested

    assert reminder_requested(text) is allowed
