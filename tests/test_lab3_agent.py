import json
from datetime import UTC, datetime
from unittest.mock import AsyncMock, MagicMock

import pytest
from mcp import types

from app.access_policy import Access, Component, Intent
from app.agent import Agent
from app.agent_audit import RequestOwner
from app.agent_mcp import MCPTools
from app.config import Settings
from app.dialogue import Dialogue
from app.llm import Completion, LLMClient, ToolCall, ToolCallCompletion
from app.mcp_client import Catalog
from app.mcp_server import TOOLS
from app.reminders import ReminderActions
from app.schedule import WEEK_URI
from app.storage import Preferences
from app.supervisor import Router, Supervisor
from app.weather import AmbiguousCity, PlaceSummary, WeatherCurrent

OWNER = RequestOwner(100, 41, 88)
TIME = datetime(2026, 10, 12, 6, 0, tzinfo=UTC)


def routed(target, reason, confidence=0.9):
    return ToolCallCompletion(
        (
            ToolCall(
                "route",
                "select_route",
                {
                    "target": target,
                    "reason": reason,
                    "confidence": confidence,
                },
            ),
        ),
        None,
        {},
    )


@pytest.fixture
def harness():
    settings = Settings(bot_token="synthetic", postgres_password="fake")
    model = AsyncMock(spec=LLMClient)
    model.settings = settings
    model.structured_arguments.return_value = {"kind": "ordinary"}
    mcp = AsyncMock(spec=MCPTools)
    mcp.catalog.return_value = Catalog(TOOLS, ())
    session = MagicMock()
    session.preferences = AsyncMock(return_value=Preferences("study", 0.3))
    session.history = AsyncMock(return_value=[])
    session.save_turn = AsyncMock()
    session.connection = AsyncMock()
    session.connection.fetchval.return_value = "Europe/Moscow"
    session.connection.fetchrow.return_value = {
        "timezone": "Europe/Moscow",
        "timezone_revision": 0,
        "update_id": None,
    }
    session.connection.transaction = MagicMock(return_value=AsyncMock())
    agent = Agent(
        Dialogue(model, settings),
        mcp,
        AsyncMock(spec=ReminderActions),
        clock=lambda: TIME,
        supervisor=Supervisor(Router(model)),
    )
    return agent, session, model


async def test_specialist_cannot_invoke_a_tool_outside_its_role(harness):
    agent, session, model = harness
    model.complete_with_tools.side_effect = [
        routed("lifestyle", "weather"),
        ToolCallCompletion(
            (
                ToolCall(
                    "attempt",
                    "add_reminder",
                    {"text": "чужая цель", "remind_at": "2026-10-13T18:00"},
                ),
            ),
            None,
            {},
        ),
    ]
    reply = await agent.respond(session, OWNER, "Какая погода?")
    assert reply.decision.reason == "invalid_arguments"
    assert [tool.name for tool in model.complete_with_tools.call_args.args[2]] == ["get_weather"]
    agent.mcp.read.assert_not_awaited()
    agent.schedule.reminders.prepare_on.assert_not_awaited()


async def test_schedule_week_dispatches_one_verified_resource_call(harness):
    agent, session, model = harness
    model.complete_with_tools.return_value = routed("schedule", "week")
    data = {
        "source": "Синтетическое расписание",
        "timezone": "Europe/Moscow",
        "days": [{"date": f"2026-10-{day}", "lessons": []} for day in range(12, 19)],
    }
    agent.mcp.read_resource.return_value = types.ReadResourceResult(
        contents=[
            types.TextResourceContents(
                uri=WEEK_URI, mimeType="application/json", text=json.dumps(data)
            )
        ]
    )
    reply = await agent.respond(session, OWNER, "Покажи расписание на эту неделю.")
    assert "2026-10-12" in reply.text and "2026-10-18" in reply.text
    assert "Синтетическое расписание" in reply.text
    agent.mcp.read_resource.assert_awaited_once_with(
        WEEK_URI, access=Access(Component.SCHEDULE, Intent.USER_QUERY)
    )
    agent.mcp.read.assert_not_awaited()
    model.complete_with_tools.assert_awaited_once()
    session.save_turn.assert_not_awaited()
    assert reply.source == "Покажи расписание на эту неделю."


@pytest.mark.parametrize(
    "uri,mime,zone,days",
    [
        ("schedule://other-week", "application/json", "Europe/Moscow", range(12, 19)),
        (WEEK_URI, "text/plain", "Europe/Moscow", range(12, 19)),
        (WEEK_URI, "application/json", "Not/AZone", range(12, 19)),
        (WEEK_URI, "application/json", "Europe/Moscow", range(19, 26)),
        (WEEK_URI, "application/json", "UTC", range(12, 19)),
        (WEEK_URI, "application/json", "Europe/Moscow", [12, 12, 14, 15, 16, 17, 18]),
        (WEEK_URI, "application/json", "Europe/Moscow", range(13, 20)),
    ],
)
async def test_week_rejects_mismatched_metadata_or_calendar(harness, uri, mime, zone, days):
    agent, session, model = harness
    model.complete_with_tools.return_value = routed("schedule", "week")
    data = {
        "source": "Поддельный источник",
        "timezone": zone,
        "days": [{"date": f"2026-10-{day}", "lessons": []} for day in days],
    }
    agent.mcp.read_resource.return_value = types.ReadResourceResult(
        contents=[types.TextResourceContents(uri=uri, mimeType=mime, text=json.dumps(data))]
    )
    reply = await agent.respond(session, OWNER, "Расписание на неделю")
    assert reply.decision.reason == "mcp_invalid_result"
    assert "Поддельный источник" not in reply.text
    session.save_turn.assert_not_awaited()


async def test_specialist_without_any_allowed_published_tool_reports_unavailability(harness):
    agent, session, model = harness
    model.complete_with_tools.return_value = routed("lifestyle", "weather")
    agent.mcp.catalog.return_value = Catalog(
        tuple(tool for tool in TOOLS if tool.name != "get_weather"), ()
    )
    reply = await agent.respond(session, OWNER, "Какая погода?")
    assert reply.decision.reason == "mcp_unavailable"
    agent.mcp.read.assert_not_awaited()
    model.complete_with_tools.assert_awaited_once()
    session.save_turn.assert_not_awaited()


async def test_specialist_cannot_render_unverified_facts_as_a_plain_response(harness):
    agent, session, model = harness
    model.structured_arguments.return_value = {"kind": "reject"}
    model.complete_with_tools.side_effect = [
        routed("lifestyle", "weather"),
        Completion('{"action":"respond","message":"Сейчас 50 °C."}', {}, "stop"),
    ]
    reply = await agent.respond(session, OWNER, "Какая погода?")
    assert reply.decision.action == "refused" and reply.decision.reason == "ungrounded"
    assert "50 °C" not in reply.text
    agent.mcp.read.assert_not_awaited()
    session.save_turn.assert_not_awaited()


@pytest.mark.parametrize(
    "code,temperature,wind,expected,excluded",
    [
        (61, 9.9, 39.9, ("зонт", "куртка"), ("ветрозащитную",)),
        (61, 10, 40, ("дождевик", "ветрозащитную"), ("возьмите зонт", "куртка")),
        (71, 0, 0, ("непромокаемая обувь", "перчатки"), ("зонт",)),
        (95, 28, 1, ("гроза", "лёгкая одежда"), ("признаков осадков",)),
        (0, 15, 10, ("нужен прогноз",), ("зонт", "куртка")),
    ],
)
async def test_lifestyle_recommends_from_verified_current_conditions(
    harness, code, temperature, wind, expected, excluded
):
    agent, session, model = harness
    model.complete_with_tools.side_effect = [
        routed("lifestyle", "weather"),
        ToolCallCompletion((ToolCall("w", "get_weather", {"city": "Казань"}),), None, {}),
        Completion('{"order":"original"}', {}, "stop"),
    ]
    reading = WeatherCurrent(
        place=PlaceSummary(
            id=1,
            name="Казань",
            country="Россия",
            country_code="RU",
            region="Татарстан",
            district=None,
        ),
        temperature_c=temperature,
        weather_code=code,
        wind_speed=wind,
        observed_at=TIME,
    )
    agent.mcp.read.return_value = (
        types.CallToolResult(content=[], structuredContent=reading.model_dump(mode="json")),
    )
    reply = await agent.respond(session, OWNER, "Что надеть и брать ли зонт в Казани?")
    assert "Источник: Open-Meteo" in reply.text
    assert all(value in reply.text.lower() for value in expected)
    assert all(value not in reply.text.lower() for value in excluded)
    assert reply.facts.readings == (reading,)
    assert reply.executed == ("get_weather",)


async def test_lifestyle_requests_city_without_calling_mcp_for_weather(harness):
    agent, session, model = harness
    model.structured_arguments.return_value = {"kind": "weather"}
    model.complete_with_tools.side_effect = [
        routed("lifestyle", "weather"),
        Completion('{"action":"clarify","message":"В каком городе?"}', {}, "stop"),
    ]
    reply = await agent.respond(session, OWNER, "Стоит ли взять зонт?")
    assert reply.decision.outcome == "clarify"
    assert "городе" in reply.text
    agent.mcp.read.assert_not_awaited()


async def test_lifestyle_disambiguates_places_without_recommending_for_an_unselected_city(harness):
    agent, session, model = harness
    model.complete_with_tools.side_effect = [
        routed("lifestyle", "weather"),
        ToolCallCompletion((ToolCall("w", "get_weather", {"city": "Казань"}),), None, {}),
        Completion('{"order":"original"}', {}, "stop"),
    ]
    first = PlaceSummary(
        id=1, name="Казань", country="Россия", country_code="RU", region="Татарстан", district=None
    )
    second = first.model_copy(update={"id": 2, "region": "Другой регион"})
    value = AmbiguousCity(candidates=[first, second])
    agent.mcp.read.return_value = (
        types.CallToolResult(content=[], structuredContent=value.model_dump(mode="json")),
    )
    reply = await agent.respond(session, OWNER, "Стоит ли взять зонт в Казани?")
    assert reply.decision.reason == "ambiguous_city"
    assert reply.selection.labels == ("Казань, Россия, Татарстан", "Казань, Россия, Другой регион")
    assert "возьмите" not in reply.text.lower()
    session.save_turn.assert_not_awaited()


async def test_daily_schedule_with_no_lessons_is_distinct_from_an_error(harness):
    agent, session, model = harness
    model.structured_arguments.return_value = {"dates": ["2026-10-12"]}
    model.complete_with_tools.side_effect = [
        routed("schedule", "schedule"),
        ToolCallCompletion((ToolCall("s", "get_schedule", {"date": "2026-10-12"}),), None, {}),
        Completion('{"order":"original"}', {}, "stop"),
    ]
    agent.mcp.read.return_value = (
        types.CallToolResult(
            content=[],
            structuredContent={
                "status": "ok",
                "date": "2026-10-12",
                "lessons": [],
                "timezone": "Europe/Moscow",
                "source": "Фикстура",
            },
        ),
    )
    reply = await agent.respond(session, OWNER, "Какие у меня сегодня пары?")
    assert reply.decision.outcome == "ok"
    assert "Занятий нет." in reply.text and "Фикстура" in reply.text


@pytest.mark.parametrize(
    "target,reason,confidence,expected",
    [
        ("schedule", "schedule", 0.3, "missing"),
        ("clarify", "ambiguous", 0.9, "missing"),
    ],
)
async def test_no_tool_side_effect_for_clarification(harness, target, reason, confidence, expected):
    agent, session, model = harness
    model.complete_with_tools.return_value = routed(target, reason, confidence)
    reply = await agent.respond(session, OWNER, "Тест маршрута")
    assert reply.decision.reason == expected
    agent.mcp.catalog.assert_not_awaited()
    agent.mcp.read.assert_not_awaited()
    agent.mcp.read_resource.assert_not_awaited()
    session.save_turn.assert_not_awaited()


@pytest.mark.parametrize("mode", ["study", "translate", "review"])
async def test_legacy_dialogue_never_gets_specialist_tools(harness, mode):
    agent, session, model = harness
    session.preferences.return_value = Preferences(mode, 0.3, "английский")
    response = '{"language":"английский","reply":"Ответ"}' if mode == "translate" else "Ответ"
    model.complete_with_tools.return_value = routed("dialogue", "ordinary")
    model.complete.return_value = Completion(response, {}, "stop")
    reply = await agent.respond(session, OWNER, "Объясни множества")
    assert reply.text == "Ответ"
    assert model.complete_with_tools.await_count == (1 if mode == "study" else 0)
    agent.mcp.catalog.assert_not_awaited()
