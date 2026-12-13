import json
import sys
from datetime import UTC, datetime
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import pytest
from mcp import StdioServerParameters, types
from pydantic import ValidationError

from app.access_policy import (
    REMINDER_CONFIRMATION,
    Access,
    Component,
    Intent,
    require_read,
    require_resource,
    require_tool,
    require_write,
    resource_rights,
    tool_rights,
)
from app.agent_contracts import AgentRequest, AgentResult, RouteDecision
from app.agent_mcp import MCPTools, ReadCall, server_parameters
from app.config import Settings
from app.context import Turn
from app.llm import Completion, LLMClient, LLMError, ToolCall, ToolCallCompletion
from app.mcp_client import Catalog
from app.mcp_server import TOOLS
from app.reminder_client import ReminderMCPClient
from app.reminders import AuthorizedReminder, ReminderQuery
from app.supervisor import Router, Supervisor
from app.tool_contracts import ToolDataError

TIME = datetime(2026, 10, 12, 6, 0, tzinfo=UTC)
WEEK = "schedule://current-week"
MATERIALS = "materials://catalog"
SCHEDULE = Access(Component.SCHEDULE, Intent.USER_QUERY)
LIFESTYLE = Access(Component.LIFESTYLE, Intent.USER_QUERY)
KNOWLEDGE = Access(Component.KNOWLEDGE, Intent.USER_QUERY)


@pytest.mark.parametrize(
    "component,tools,resources",
    [
        (Component.ROUTER, set(), set()),
        (Component.DIALOGUE, set(), set()),
        (Component.SCHEDULE, {"get_schedule", "add_reminder"}, {WEEK}),
        (Component.KNOWLEDGE, {"search_materials"}, {MATERIALS}),
        (Component.LIFESTYLE, {"get_weather"}, set()),
        (Component.BRIEFING, set(), set()),
    ],
)
def test_explicit_matrix(component, tools, resources):
    scope = Access(component, Intent.USER_QUERY)
    assert tool_rights(scope) == tools
    assert resource_rights(scope) == resources


def test_revalidate_live_catalog_and_deny_unknown_even_at_high_confidence():
    catalog = Catalog(TOOLS, (types.Resource(uri=WEEK, name="Week"),))
    require_tool(catalog, SCHEDULE, "get_schedule")
    require_resource(SCHEDULE, WEEK, catalog)
    with pytest.raises(ToolDataError, match="Инструменты"):
        require_tool(Catalog((), ()), SCHEDULE, "get_schedule")
    with pytest.raises(ToolDataError, match="Инструменты"):
        require_resource(SCHEDULE, WEEK, Catalog((), ()))
    rogue = types.Tool(name="extra_get_weather", inputSchema={"type": "object"})
    with pytest.raises(ToolDataError, match="недоступна"):
        require_tool(Catalog((rogue,), ()), LIFESTYLE, rogue.name)
    with pytest.raises(ToolDataError, match="недоступна"):
        require_resource(KNOWLEDGE, WEEK, catalog)
    with pytest.raises(ToolDataError, match="недоступна"):
        require_read(SCHEDULE, "add_reminder")
    briefing = Access(Component.SCHEDULE, Intent.DAILY_BRIEFING)
    assert tool_rights(briefing) == {"get_schedule"}
    require_resource(briefing, WEEK, catalog)
    require_write(REMINDER_CONFIRMATION)
    for access in (briefing, SCHEDULE, LIFESTYLE, KNOWLEDGE):
        with pytest.raises(ToolDataError, match="недоступна"):
            require_write(access)
    with pytest.raises(TypeError):
        Access("schedule", Intent.USER_QUERY)


def request():
    return AgentRequest(actor_id=123456789, text="Покажи пары", occurred_at=TIME, timezone="UTC")


@pytest.mark.parametrize(
    "fields",
    [
        {"actor_id": "42"},
        {"actor_id": 0},
        {"occurred_at": TIME.replace(tzinfo=None)},
        {"timezone": "Mars/Local"},
        {"owner_override": 999},
        {"version": 2},
    ],
)
def test_request_rejects_bad_identity_time_zone_and_version(fields):
    with pytest.raises(ValidationError):
        AgentRequest.model_validate({**request().model_dump(), **fields})


@pytest.fixture
def router():
    llm = AsyncMock(spec=LLMClient)
    llm.settings = Settings(bot_token="synthetic", postgres_password="fake")
    return Router(llm)


def route(**arguments):
    return ToolCallCompletion((ToolCall("route", "select_route", arguments),), None, {})


async def test_router_exposes_only_decision_schema_and_minimal_context(router):
    router.client.complete_with_tools.return_value = route(
        target="schedule", confidence=0.6, reason="schedule"
    )
    existing = [Turn("Старая историческая фраза", "Ответ")] * 5 + [
        Turn("Предыдущий вопрос", "Текст")
    ]
    assignment = await Supervisor(router).assign(request(), existing)
    assert assignment.access == SCHEDULE
    messages, temperature, tools = router.client.complete_with_tools.call_args.args
    assert temperature == 0.3
    assert [tool.name for tool in tools] == ["select_route"]
    assert router.client.complete_with_tools.call_args.kwargs == {"force_tool": "select_route"}
    assert len(messages) == 6
    context = json.dumps(messages)
    assert "123456789" not in context
    assert str(assignment.request.trace_id) not in context


@pytest.mark.parametrize(
    "data",
    [
        {"target": "unknown", "confidence": 1.0, "reason": "weather"},
        {"target": "schedule", "confidence": True, "reason": "schedule"},
        {"target": "schedule", "confidence": 1.1, "reason": "schedule"},
        {"target": "schedule", "confidence": float("nan"), "reason": "schedule"},
        {"target": "schedule", "confidence": "1.0", "reason": "schedule"},
        {"target": "schedule", "confidence": 1.0, "reason": "schedule", "actor_id": 42},
        {"target": "lifestyle", "confidence": 1.0, "reason": "schedule"},
    ],
)
async def test_invalid_model_route_does_not_grant_authority(router, data):
    router.client.complete_with_tools.return_value = route(**data)
    assignment = await Supervisor(router).assign(request(), [])
    assert assignment.access is None
    assert assignment.decision.reason == "invalid"


async def test_low_confidence_and_invalid_wire_response_fail_closed(router):
    supervisor = Supervisor(router)
    router.client.complete_with_tools.return_value = route(
        target="schedule", confidence=0.59, reason="schedule"
    )
    assert (await supervisor.assign(request(), [])).decision.reason == "low"
    router.client.complete_with_tools.return_value = Completion("schedule", {}, "stop")
    assert (await supervisor.assign(request(), [])).access is None
    router.client.complete_with_tools.side_effect = LLMError("invalid")
    assert (await supervisor.assign(request(), [])).access is None
    router.client.complete_with_tools.side_effect = LLMError("unavailable")
    with pytest.raises(LLMError, match="unavailable"):
        await supervisor.assign(request(), [])


async def test_supervisor_revalidates_route_and_rejects_another_domains_result():
    stub = MagicMock()
    stub.choose = AsyncMock(
        return_value=RouteDecision.model_construct(
            target="schedule", confidence=1.5, reason="schedule"
        )
    )
    supervisor = Supervisor(stub)
    assert (await supervisor.assign(request(), [])).access is None
    stub.choose.return_value = RouteDecision(target="schedule", confidence=0.9, reason="schedule")
    assigned = await supervisor.assign(request(), [])
    with pytest.raises(ToolDataError, match="недоступна"):
        supervisor.accept(
            assigned,
            AgentResult(
                status="success",
                message="Чужие данные",
                confidence=0.9,
                used_tools=("get_weather",),
            ),
        )
    write = AgentResult(
        status="success", message="Создано", confidence=0.9, used_tools=("add_reminder",)
    )
    with pytest.raises(ToolDataError, match="недоступна"):
        supervisor.accept(assigned, write)
    write.validate_for(REMINDER_CONFIRMATION)
    with pytest.raises(ValidationError):
        supervisor.accept(
            assigned,
            AgentResult.model_construct(status="not_a_status", message="test", confidence=1),
        )


async def test_transport_refuses_cross_role_calls_before_opening_subprocess(monkeypatch):
    spy = AsyncMock()
    monkeypatch.setattr(MCPTools, "_read", spy)
    monkeypatch.setattr(MCPTools, "_read_resource", spy)
    client = MCPTools(StdioServerParameters(command="unused"))
    with pytest.raises(ToolDataError, match="недоступна"):
        await client.read(
            (
                ReadCall("get_schedule", {"date": "2026-10-12"}),
                ReadCall("get_weather", {"city": "x"}),
            ),
            access=SCHEDULE,
        )
    with pytest.raises(ToolDataError, match="недоступна"):
        await client.read_resource(WEEK, access=KNOWLEDGE)
    with pytest.raises(ToolDataError, match="недоступна"):
        await ReminderMCPClient(client.server).consume(
            AuthorizedReminder(ReminderQuery(text="x", remind_at="2027-01-03T08:30Z"), {}),
            access=LIFESTYLE,
        )
    spy.assert_not_awaited()


async def test_resource_reads_over_real_stdio_and_checks_live_catalog():
    settings = Settings(bot_token="synthetic", postgres_password="fake")
    client = MCPTools(server_parameters(settings))
    result = await client.read_resource(WEEK, access=SCHEDULE)
    body = json.loads(result.contents[0].text)
    assert len(body["days"]) == 7
    result = await client.read_resource(MATERIALS, access=KNOWLEDGE)
    assert len(json.loads(result.contents[0].text)["documents"]) == 4
    fixture = Path(__file__).with_name("fixtures") / "mcp_catalog_server.py"
    missing = MCPTools(StdioServerParameters(command=sys.executable, args=[str(fixture)]))
    with pytest.raises(ToolDataError, match="Инструменты"):
        await missing.read_resource(MATERIALS, access=KNOWLEDGE)
