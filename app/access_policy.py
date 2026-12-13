"""Права на MCP, заданные компонентом приложения и намерением запроса."""

from dataclasses import dataclass
from enum import Enum

from app.mcp_client import Catalog
from app.tool_contracts import ToolDataError

READ_TOOLS = frozenset({"get_weather", "get_schedule", "search_materials"})
WRITE_TOOL = "add_reminder"


class Component(Enum):
    ROUTER = "router"
    DIALOGUE = "dialogue"
    SCHEDULE = "schedule"
    KNOWLEDGE = "knowledge"
    LIFESTYLE = "lifestyle"
    BRIEFING = "briefing"
    LAB2 = "lab2"


class Intent(Enum):
    USER_QUERY = "user_query"
    DAILY_BRIEFING = "daily_briefing"
    CONFIRMED_REMINDER = "confirmed_reminder"


@dataclass(frozen=True)
class Access:
    component: Component
    intent: Intent

    def __post_init__(self) -> None:
        if not isinstance(self.component, Component) or not isinstance(self.intent, Intent):
            raise TypeError("Access requires trusted component and intent")


LAB2_ACCESS = Access(Component.LAB2, Intent.USER_QUERY)
REMINDER_CONFIRMATION = Access(Component.SCHEDULE, Intent.CONFIRMED_REMINDER)

_TOOL_RIGHTS = {
    Component.SCHEDULE: frozenset({"get_schedule", WRITE_TOOL}),
    Component.KNOWLEDGE: frozenset({"search_materials"}),
    Component.LIFESTYLE: frozenset({"get_weather"}),
    Component.LAB2: frozenset({"get_weather", "get_schedule", WRITE_TOOL}),
}
_RESOURCE_RIGHTS = {
    Component.SCHEDULE: frozenset({"schedule://current-week"}),
    Component.KNOWLEDGE: frozenset({"materials://catalog"}),
}


def tool_rights(access: Access) -> frozenset[str]:
    permitted = _TOOL_RIGHTS.get(access.component, frozenset())
    if access.intent is Intent.CONFIRMED_REMINDER:
        return frozenset({WRITE_TOOL}) if access.component is Component.SCHEDULE else frozenset()
    if access.intent is Intent.DAILY_BRIEFING:
        return permitted & READ_TOOLS if access.component is not Component.LAB2 else frozenset()
    return permitted


def resource_rights(access: Access) -> frozenset[str]:
    if access.intent is Intent.CONFIRMED_REMINDER:
        return frozenset()
    return _RESOURCE_RIGHTS.get(access.component, frozenset())


def require_read(access: Access, name: str) -> None:
    if name not in READ_TOOLS or name not in tool_rights(access):
        raise ToolDataError("access_denied")


def require_write(access: Access) -> None:
    if access != REMINDER_CONFIRMATION:
        raise ToolDataError("access_denied")


def require_tool(catalog: Catalog, access: Access, name: str) -> None:
    if name not in tool_rights(access):
        raise ToolDataError("access_denied")
    if not any(tool.name == name for tool in catalog.tools):
        raise ToolDataError("mcp_unavailable")


def require_resource(access: Access, uri: str, catalog: Catalog | None = None) -> None:
    if uri not in resource_rights(access):
        raise ToolDataError("access_denied")
    if catalog is not None and not any(resource.uri == uri for resource in catalog.resources):
        raise ToolDataError("mcp_unavailable")
