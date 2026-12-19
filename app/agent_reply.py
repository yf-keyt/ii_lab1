"""Ответ прикладного сервиса и данные для Telegram."""

from dataclasses import dataclass, field
from uuid import UUID

from app.agent_audit import Decision
from app.agent_contracts import EmptyFacts, Facts
from app.reminders import Proposal


@dataclass(frozen=True)
class WeatherSelection:
    id: UUID
    labels: tuple[str, ...]


@dataclass(frozen=True)
class AgentReply:
    text: str
    decision: Decision
    proposal: Proposal | None = None
    selection: WeatherSelection | None = None
    markdown: bool = False
    truncated: bool = False
    facts: Facts = field(default_factory=EmptyFacts)
    executed: tuple[str, ...] = ()
    source: str | None = None
    language: str | None = None
    clarification: bool = False


def failure_decision(code: str, *, tool: str | None = None, argument: str = "") -> Decision:
    return Decision(
        "refused" if tool is None else "read",
        (tool,) if tool else (),
        argument,
        "passed" if tool else "failed",
        "unavailable" if code.endswith("unavailable") else "failed",
        code,
    )
