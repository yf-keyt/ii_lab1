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
    agent.dialogue.client.structured_arguments.return_value = {"kind": "reject"}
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
    agent.dialogue.client.structured_arguments.return_value = {"kind": "reject"}
    agent.dialogue.client.complete_with_tools.return_value = text_reply(
        action, "**Напоминание** успешно создано. ID 777"
    )
    reply = await agent.respond(session, OWNER, "Получилось?")
    assert "777" not in reply.text and reply.decision.outcome != "ok"
    session.save_turn.assert_not_awaited()


async def test_recovery_cannot_bypass_the_guard(harness):
    agent, session = harness
    agent.dialogue.client.structured_arguments.return_value = {"kind": "reject"}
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
    reply = await agent.respond(session, OWNER, query)
    assert reply.text == answer and reply.source == query
    session.save_turn.assert_not_awaited()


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
    agent.dialogue.client.structured_arguments.return_value = {"kind": "missing_time"}
    agent.dialogue.client.complete_with_tools.return_value = calls(
        ToolCall("r", "add_reminder", {"text": "вернуть книгу", "remind_at": "2090-10-11T11:10"})
    )
    reply = await agent.respond(session, OWNER, text)
    assert reply.decision.action == "clarify" and "сколько" in reply.text
    agent.reminders.prepare_on.assert_not_awaited()


async def test_schedule_today_uses_group_date_even_when_user_is_behind(harness):
    agent, session = harness
    agent.dialogue.client.structured_arguments.return_value = {"dates": ["2026-10-12"]}
    agent.clock = lambda: datetime(2026, 10, 11, 22, 30, tzinfo=UTC)
    session.connection.fetchrow.return_value["timezone"] = "UTC"
    agent.dialogue.client.complete_with_tools.side_effect = [
        calls(ToolCall("s", "get_schedule", {"date": "2026-10-12"})),
        Completion('{"order":"original"}', {}, "stop"),
    ]
    agent.mcp.read.return_value = (schedule(),)
    reply = await agent.respond(session, OWNER, "Пары сегодня?")
    assert agent.mcp.read.call_args.args[0][0].arguments["date"] == "2026-10-12"
    assert "Алгоритмы" in reply.text
    system = agent.dialogue.client.complete_with_tools.await_args_list[0].args[0][0]["content"]
    assert "2026-10-12" in system and "Europe/Moscow" in system


@pytest.mark.parametrize(
    "query,claim",
    [
        ("А в Москве?", "В Москве +11 °C, облачно."),
        ("Что у меня завтра?", "Первая пара в 10:00, аудитория 301."),
        ("Во сколько первая пара?", "Сегодня в 12:00."),
        ("Как там на улице?", "Сейчас температура 18 градусов."),
        ("Будет ли снег?", "Нет."),
        ("Оповести меня в 18:30", "Хорошо!"),
        ("Что такое JSON? Заодно напомни через час", "Напоминание создано."),
    ],
)
async def test_indirect_request_does_not_make_an_unsupported_result_valid(harness, query, claim):
    agent, session = harness
    agent.dialogue.client.structured_arguments.return_value = {"kind": "reject"}
    agent.dialogue.client.complete_with_tools.return_value = text_reply("respond", claim)
    reply = await agent.respond(session, OWNER, query)
    assert reply.decision.outcome != "ok" and claim not in reply.text
    session.save_turn.assert_not_awaited()


@pytest.mark.parametrize(
    "query",
    [
        "Дай пару примеров list comprehension",
        "Как меняется температура модели при настройке LLM?",
        "Как объявить class в Python?",
        "Поясни разницу между прогнозом и классификацией в ML",
    ],
)
async def test_incidental_keywords_do_not_block_study(harness, query):
    agent, session = harness
    agent.dialogue.client.complete_with_tools.return_value = text_reply("respond", "Учебный ответ")
    answer = await agent.respond(session, OWNER, query)
    assert answer.text == "Учебный ответ"


async def test_cannot_read_the_wrong_tool_for_a_recognized_request(harness):
    agent, session = harness
    agent.dialogue.client.structured_arguments.return_value = {"dates": []}
    agent.dialogue.client.complete_with_tools.return_value = calls(
        ToolCall("s", "get_schedule", {"date": "2026-10-12"})
    )
    reply = await agent.respond(session, OWNER, "Какая погода в Москве?")
    assert reply.decision.outcome != "ok"
    agent.mcp.read.assert_not_awaited()


async def test_asking_for_text_preserves_an_explicit_time(harness):
    agent, session = harness
    agent.dialogue.client.structured_arguments.return_value = {"kind": "subject"}
    agent.dialogue.client.complete_with_tools.return_value = text_reply(
        "clarify", "О чём напомнить?"
    )
    reply = await agent.respond(session, OWNER, "Напомни завтра в 19:00")
    assert "О чём" in reply.text and reply.decision.action == "clarify"


async def test_negative_or_quoted_request_cannot_create_proposal(harness):
    agent, session = harness
    agent.dialogue.client.structured_arguments.return_value = {"kind": "reject"}
    agent.dialogue.client.complete_with_tools.return_value = calls(
        ToolCall("r", "add_reminder", {"text": "проверить", "remind_at": "2026-10-13T19:00"})
    )
    for query in (
        "Не напоминай мне завтра в 19:00 проверить",
        "Переведи: напомни завтра в 19:00 проверить",
        "Не создавай напоминание на завтра в 19:00",
    ):
        assert not (await agent.respond(session, OWNER, query)).proposal
    agent.reminders.prepare_on.assert_not_awaited()


@pytest.mark.parametrize(
    "target,change",
    [
        ("get_weather", {"observed_at": "2026-10-12T09:00:00+03:00"}),
        ("get_weather", {"observed_at": "2026-10-12T09:00:00"}),
        ("get_weather", {"name": "Омск"}),
        ("get_schedule", {"timezone": "UTC"}),
    ],
)
async def test_tool_answers_require_matching_place_and_zone(harness, target, change):
    from test_agent import SCHEDULE, WEATHER, weather

    agent, session = harness
    agent.dialogue.client.structured_arguments.return_value = {"dates": ["2026-10-12"]}
    is_weather = target == "get_weather"
    model = agent.dialogue.client.complete_with_tools
    model.side_effect = [
        calls(WEATHER if is_weather else SCHEDULE),
        Completion('{"order":"original"}', {}, "stop"),
    ]
    result = weather() if is_weather else schedule()
    data = result.structured_content
    (data["place"] if "name" in change else data).update(change)
    agent.mcp.read.return_value = (result,)
    reply = await agent.respond(session, OWNER, "Погода в Казани" if is_weather else "Расписание")
    assert reply.decision.reason == "mcp_invalid_result" and "09:00 UTC" not in reply.text
    session.save_turn.assert_not_awaited()
    assert model.await_count == 1


async def test_actual_routing_prompt_and_followup_obey_input_budget(harness):
    from app.context import estimate_tokens
    from app.prompts import PROMPTS

    agent, session = harness
    session.connection.fetchrow.return_value.update(
        reference_at=agent.clock(),
        update_id=45,
        request="Напомни про отчёт",
        question="Во сколько?",
    )
    text = "x" * (
        agent.dialogue.settings.history_max_tokens - estimate_tokens(PROMPTS["study"]) - 16
    )
    assert (await agent.respond(session, OWNER, text)).decision.reason == "long"
    agent.dialogue.client.complete_with_tools.assert_not_awaited()


async def test_recover_followup_keeps_the_original_question(harness):
    agent, session = harness
    agent.dialogue.client.structured_arguments.side_effect = [
        {"action": "continue", "reference": "original"},
        {"kind": "time"},
    ]
    session.connection.fetchrow.return_value.update(
        reference_at=agent.clock(),
        update_id=45,
        request="Напомни про отчёт",
        question="Во сколько?",
    )
    model = agent.dialogue.client.complete_with_tools
    model.side_effect = [
        Completion("Неизвестно", {}, "stop"),
        calls(
            ToolCall("r", "return_text_decision", {"action": "clarify", "message": "Сохранено!"})
        ),
    ]
    reply = await agent.respond(session, OWNER, "Вечером")
    assert reply.text == "Во сколько напомнить?"
    assert "Напомни про отчёт" in str(model.call_args.args[0])


async def test_two_relative_schedule_days_cross_year_in_school_zone(harness):
    agent, session = harness
    agent.dialogue.client.structured_arguments.return_value = {
        "dates": ["2026-12-31", "2027-01-01"]
    }
    agent.clock = lambda: datetime(2026, 12, 30, 22, 10, tzinfo=UTC)
    session.connection.fetchrow.return_value["timezone"] = None
    agent.dialogue.client.complete_with_tools.side_effect = [
        calls(
            *(
                ToolCall(str(i), "get_schedule", {"date": date})
                for i, date in enumerate(("2026-12-31", "2027-01-01"))
            )
        ),
        Completion('{"order":"original"}', {}, "stop"),
    ]
    first, second = schedule(), schedule()
    first.structured_content["date"] = "2026-12-31"
    second.structured_content["date"] = "2027-01-01"
    agent.mcp.read.return_value = (first, second)
    reply = await agent.respond(session, OWNER, "Покажи расписание на сегодня и завтра")
    assert reply.decision.outcome == "ok" and "2027-01-01" in reply.text
    received = agent.dialogue.client.complete_with_tools.call_args.args[0]
    assert "2027-01-01" in received[2]["tool_calls"][1]["function"]["arguments"]


@pytest.mark.parametrize(
    "subject,accepted",
    [
        ("ПРОВЕРИТЬ отчёт", True),
        ("проверить отчет.", True),
        ("отч", False),
        ("другой отчёт", False),
        ("...", False),
        ("заказать 5 кг", False),
    ],
)
def test_subject_must_come_from_user_message(subject, accepted):
    from app.understanding import grounded_subject

    assert grounded_subject(subject, "Напомни проверить отчёт", "Заказать 0.5 кг") is accepted


async def test_relative_schedule_with_missing_call_asks_before_reading(harness):
    from test_agent import SCHEDULE

    agent, session = harness
    agent.dialogue.client.structured_arguments.return_value = {
        "dates": ["2026-10-12", "2026-10-13"]
    }
    agent.dialogue.client.complete_with_tools.return_value = calls(SCHEDULE)
    reply = await agent.respond(session, OWNER, "Расписание на сегодня и завтра")
    assert reply.decision.reason == "schedule_dates"
    agent.mcp.read.assert_not_awaited()


def test_city_matching_includes_disambiguation():
    from test_agent import weather

    from app.weather import PlaceSummary

    place = PlaceSummary.model_validate(weather().structured_content["place"])
    assert place.matches("КАЗАНЬ, ru, Татарстан")
    assert place.matches("Казань, Россия")
    assert not place.matches("Казань, GE")
    assert not place.matches("Казань, RU, Кировская область")


async def test_weather_routing_preserves_explicit_qualifiers(harness):
    from test_agent import result

    agent, session = harness
    model = agent.dialogue.client.complete_with_tools
    city = "Валенсия, Испания, Валенсия"
    model.return_value = calls(ToolCall("w", "get_weather", {"city": city}))
    agent.mcp.read.return_value = (result({"status": "not_found", "source": "Open-Meteo"}),)
    query = "Какая погода в Валенсии, Испания, Валенсия?"
    await agent.respond(session, OWNER, query)
    messages = model.await_args.args[0]
    assert messages[-1]["content"] == query
    offered = model.await_args.args[2]
    weather_tool = next(tool for tool in offered if tool.name == "get_weather")
    assert "Страну и регион включай только из запроса" in weather_tool.description
    assert "'Валенсия' → 'Валенсия'" in weather_tool.description
    assert "'Валенсия, Испания' → 'Валенсия, Испания'" in weather_tool.description
    assert agent.mcp.read.await_args.args[0][0].arguments == {"city": city}
