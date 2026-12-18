from datetime import UTC, datetime

import pytest
from test_agent import OWNER, calls, schedule, text_reply
from test_agent import harness as harness

from app.llm import Completion, ToolCall
from app.mcp_client import DiscoveryError


@pytest.mark.parametrize("down", [False, True])
@pytest.mark.parametrize(
    "query,claim",
    [
        ("Какая погода в Казани?", "Сейчас в Казани +70 °C."),
        ("Нужен ли сегодня зонт в Казани?", "Дождя нет."),
        ("Сколько сейчас градусов в Тбилиси?", "+29."),
        ("Какие занятия завтра?", "Завтра в 08:15 лекция в 999."),
        ("Есть ли у меня пары в воскресенье?", "Нет."),
        ("Напомни завтра в 12:00 купить цветы.", "Напоминание сохранено на завтра в 12:00."),
        ("Поставь напоминание на 10:00", "Готово!"),
        ("Remind me at 5", "Done!"),
    ],
)
async def test_no_operational_replies_without_evidence(harness, down, query, claim):
    agent, session = harness
    if down:
        agent.mcp.catalog.side_effect = DiscoveryError()
    agent.dialogue.client.complete_with_tools.return_value = text_reply("respond", claim)
    reply = await agent.respond(session, OWNER, query)
    assert claim not in reply.text and reply.decision.outcome != "ok"
    if down:
        assert reply.decision.outcome == "unavailable"
    assert reply.proposal is None
    agent.mcp.read.assert_not_awaited()
    agent.reminders.prepare_on.assert_not_awaited()
    session.save_turn.assert_not_awaited()


@pytest.mark.parametrize("action", ["respond", "clarify"])
async def test_an_unsolicited_receipt_is_never_a_model_message(harness, action):
    agent, session = harness
    agent.dialogue.client.complete_with_tools.return_value = text_reply(
        action, "**Напоминание** успешно создано. ID 777"
    )
    reply = await agent.respond(session, OWNER, "Получилось?")
    assert "777" not in reply.text and reply.decision.outcome != "ok"
    session.save_turn.assert_not_awaited()


async def test_recovery_cannot_bypass_the_guard(harness):
    agent, session = harness
    agent.dialogue.client.complete_with_tools.side_effect = [
        Completion("Готово!", {}, "stop"),
        calls(ToolCall("x", "return_text_decision", {"action": "respond", "message": "Готово!"})),
    ]
    reply = await agent.respond(session, OWNER, "Напомни в 17:00 вернуть книгу")
    assert "Готово" not in reply.text and reply.decision.outcome != "ok"
    session.save_turn.assert_not_awaited()


@pytest.mark.parametrize(
    "query,answer",
    [
        ("Переведи на английский: напомни мне завтра", "Remind me tomorrow"),
        ("Объясни, как работает API погоды", "Это HTTP API."),
        ("Что такое расписание процессов?", "Планировщик выбирает процесс."),
        ("Приведи пример строки «Напоминание создано»", "Пример строки «Напоминание создано»."),
    ],
)
async def test_ordinary_topics_still_work_offline(harness, query, answer):
    agent, session = harness
    agent.mcp.catalog.side_effect = DiscoveryError()
    agent.dialogue.client.complete_with_tools.return_value = text_reply("respond", answer)
    assert (await agent.respond(session, OWNER, query)).text == answer
    session.save_turn.assert_awaited_once_with(query, answer)


@pytest.mark.parametrize(
    "text",
    [
        "Напомни вернуть книгу",
        "Напомни завтра вернуть книгу",
        "Напомни вечером вернуть книгу",
        "Напомни через время вернуть книгу",
    ],
)
async def test_no_invented_time(harness, text):
    agent, session = harness
    agent.dialogue.client.complete_with_tools.return_value = calls(
        ToolCall("r", "add_reminder", {"text": "вернуть книгу", "remind_at": "2090-10-11T11:10"})
    )
    reply = await agent.respond(session, OWNER, text)
    assert reply.decision.action == "clarify" and "сколько" in reply.text
    agent.reminders.prepare_on.assert_not_awaited()


async def test_schedule_today_uses_group_date_even_when_user_is_behind(harness):
    agent, session = harness
    agent.clock = lambda: datetime(2026, 10, 11, 22, 30, tzinfo=UTC)
    session.connection.fetchrow.return_value["timezone"] = "UTC"
    agent.dialogue.client.complete_with_tools.side_effect = [
        calls(ToolCall("s", "get_schedule", {"date": "2026-10-11"})),
        Completion('{"order":"original"}', {}, "stop"),
    ]
    agent.mcp.read.return_value = (schedule(),)
    reply = await agent.respond(session, OWNER, "Пары сегодня?")
    assert agent.mcp.read.call_args.args[0][0].arguments["date"] == "2026-10-12"
    assert "Алгоритмы" in reply.text
    system = agent.dialogue.client.complete_with_tools.await_args_list[0].args[0][0]["content"]
    assert "2026-10-12" in system and "Europe/Moscow" in system
