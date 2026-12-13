"""Версия 1 внутренних контрактов Router и специалистов."""

from typing import Annotated, Literal
from uuid import UUID, uuid4

from pydantic import AwareDatetime, Field, FiniteFloat, model_validator

from app.access_policy import (
    REMINDER_CONFIRMATION,
    WRITE_TOOL,
    Access,
    Component,
    Intent,
    tool_rights,
)
from app.reminder_time import zone_for
from app.schedule import DailySchedule, WeeklySchedule
from app.tool_contracts import ToolDataError, ToolModel
from app.weather import AmbiguousCity, CityNotFound, WeatherCurrent

ROUTING_CONTRACT_VERSION = 1

Target = Literal["schedule", "knowledge", "lifestyle", "dialogue", "clarify"]
ToolName = Literal["get_schedule", "add_reminder", "search_materials", "get_weather"]
Confidence = Annotated[FiniteFloat, Field(ge=0, le=1)]


class RouteDecision(ToolModel, frozen=True):
    target: Target
    confidence: Confidence
    reason: Literal[
        "schedule", "week", "materials", "weather", "ordinary", "ambiguous", "invalid", "low"
    ]

    @model_validator(mode="after")
    def reason_matches_route(self) -> "RouteDecision":
        expected = {
            "schedule": {"schedule", "week"},
            "knowledge": {"materials"},
            "lifestyle": {"weather"},
            "dialogue": {"ordinary"},
            "clarify": {"ambiguous", "invalid", "low"},
        }
        if self.reason not in expected[self.target]:
            raise ValueError("Inconsistent route reason")
        return self


class AgentRequest(ToolModel, frozen=True):
    version: Literal[1] = ROUTING_CONTRACT_VERSION
    request_id: UUID = Field(default_factory=uuid4)
    trace_id: UUID = Field(default_factory=uuid4)
    actor_id: int = Field(gt=0, lt=2**63)
    text: str = Field(min_length=1, max_length=4096)
    intent: Literal[Intent.USER_QUERY, Intent.DAILY_BRIEFING] = Intent.USER_QUERY
    occurred_at: AwareDatetime
    timezone: str | None = None

    @model_validator(mode="after")
    def check_timezone(self) -> "AgentRequest":
        if self.timezone is not None:
            try:
                zone_for(self.timezone)
            except ToolDataError:
                raise ValueError("Invalid user timezone") from None
        return self


class ScheduleFacts(ToolModel):
    kind: Literal["schedule"] = "schedule"
    schedules: tuple[DailySchedule | WeeklySchedule, ...] = Field(min_length=1, max_length=2)


class WeatherFacts(ToolModel):
    kind: Literal["weather"] = "weather"
    readings: tuple[WeatherCurrent | CityNotFound | AmbiguousCity, ...] = Field(
        min_length=1, max_length=2
    )


class MaterialReference(ToolModel):
    document_id: str = Field(min_length=1, max_length=128)
    section_id: str = Field(min_length=1, max_length=128)
    title: str = Field(min_length=1, max_length=200)
    excerpt: str = Field(min_length=1, max_length=2000)


class KnowledgeFacts(ToolModel):
    kind: Literal["knowledge"] = "knowledge"
    references: tuple[MaterialReference, ...] = Field(min_length=1, max_length=5)


class EmptyFacts(ToolModel):
    kind: Literal["empty"] = "empty"


Facts = Annotated[
    ScheduleFacts | WeatherFacts | KnowledgeFacts | EmptyFacts, Field(discriminator="kind")
]


class AgentResult(ToolModel):
    version: Literal[1] = ROUTING_CONTRACT_VERSION
    status: Literal["success", "needs_clarification", "not_found", "failed"]
    message: str = Field(max_length=40000)
    confidence: Confidence
    facts: Facts = Field(default_factory=EmptyFacts)
    used_tools: tuple[ToolName, ...] = Field(default=(), max_length=2)
    error_code: str | None = Field(default=None, pattern=r"^[a-z][a-z0-9_]{0,63}$")

    @model_validator(mode="after")
    def check_error(self) -> "AgentResult":
        if (self.status == "failed") != (self.error_code is not None):
            raise ValueError("A failed result requires exactly one error code")
        if self.status == "failed" and self.facts.kind != "empty":
            raise ValueError("An invalid result cannot claim verified facts")
        return self

    def validate_for(self, access: Access) -> None:
        kinds = {
            Component.SCHEDULE: "schedule",
            Component.KNOWLEDGE: "knowledge",
            Component.LIFESTYLE: "weather",
        }
        if self.facts.kind != "empty" and self.facts.kind != kinds.get(access.component):
            raise ToolDataError("mcp_invalid_result")
        if WRITE_TOOL in self.used_tools and access != REMINDER_CONFIRMATION:
            raise ToolDataError("access_denied")
        if any(name not in tool_rights(access) for name in self.used_tools):
            raise ToolDataError("access_denied")
