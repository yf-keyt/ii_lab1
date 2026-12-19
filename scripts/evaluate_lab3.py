"""Воспроизводимый эксперимент Router и Supervisor на бесплатном OpenRouter."""

import argparse
import asyncio
import hashlib
import json
import time
from dataclasses import replace
from datetime import datetime
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock
from uuid import UUID

from aiohttp import ClientSession
from mcp import types

from app.access_policy import require_read, require_resource, require_tool
from app.agent import Agent
from app.agent_audit import RequestOwner
from app.agent_contracts import AgentRequest
from app.agent_mcp import MCPTools, server_parameters
from app.config import Settings
from app.context import Turn
from app.dialogue import Dialogue
from app.llm import LLMClient, LLMError
from app.materials import (
    SEARCH_TOOL,
    MaterialQuery,
    MaterialSearchResult,
    load_corpus,
    query_terms,
)
from app.reminder_time import normalize_time, zone_for
from app.reminders import Proposal
from app.schedule import WEEK_URI, Schedule, ScheduleQuery
from app.storage import Preferences
from app.supervisor import MIN_CONFIDENCE, Router, Supervisor
from app.tool_contracts import ToolDataError
from app.weather import PlaceSummary, WeatherCurrent, WeatherQuery
from scripts.evaluate_lab2 import write_json

ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "docs/evaluation/lab3-routing.json"
SCHEDULE_DATA = ROOT / "app/data/schedule.example.json"
MODEL = "nvidia/nemotron-3-ultra-550b-a55b:free"
PROVIDER = "https://openrouter.ai/api/v1"
COOLDOWN = 3.25
ROUTING_TEMPERATURE = 0.3
MAX_TOKENS = 1024


class RecordedRouter(Router):
    proposed = None

    async def choose(self, request, history):
        self.proposed = await super().choose(request, history)
        return self.proposed


class RecordedSupervisor(Supervisor):
    assignment = None

    async def assign(self, request, history):
        self.assignment = await super().assign(request, history)
        return self.assignment


class EvaluationClient(LLMClient):
    def __init__(self, settings, session):
        super().__init__(settings, session)
        self.next_call = 0.0
        self.calls = []

    async def _request(self, messages, temperature, tools, *, force_tool=None):
        await asyncio.sleep(max(0, self.next_call - time.monotonic()))
        self.next_call = time.monotonic() + COOLDOWN
        record = {"stage": "router" if force_tool == "select_route" else "specialist"}
        self.calls.append(record)
        try:
            answer = await super()._request(messages, temperature, tools, force_tool=force_tool)
        except LLMError as error:
            record.update(error=error.kind, usage=None)
            raise
        record.update(error=None, usage=answer.usage)
        return answer


class EvaluationSession:
    def __init__(self, zone, city):
        self.connection = AsyncMock()
        self.connection.fetchval.return_value = zone
        self.connection.fetchrow.return_value = {
            "timezone": zone,
            "timezone_revision": 0,
            "update_id": None,
        }
        self.connection.transaction = MagicMock(return_value=AsyncMock())
        self.turns = [Turn(f"Мой город для погоды — {city}.", "Учту город в запросах о погоде.")]

    async def preferences(self):
        return Preferences("study", ROUTING_TEMPERATURE)

    async def history(self):
        return self.turns.copy()

    async def save_turn(self, *_):
        pass


class ControlledBoundaries:
    """Локальный снимок источников; подготовка проверяется без записи."""

    def __init__(self, catalog, now, zone, city):
        self.tool_catalog = catalog
        self.now, self.zone, self.city = now, zone, city
        self.schedule = Schedule(SCHEDULE_DATA, zone_for(zone), clock=lambda: now)
        self.tools = []
        self.resources = []
        self.prepared = False

    async def catalog(self):
        return self.tool_catalog

    async def read_resource(self, uri, *, access):
        require_resource(access, uri, self.tool_catalog)
        self.resources.append(uri)
        data = await self.schedule.current_week() if uri == WEEK_URI else load_corpus().catalog
        return types.ReadResourceResult(
            contents=[
                types.TextResourceContents(
                    uri=uri, mimeType="application/json", text=data.model_dump_json()
                )
            ]
        )

    async def read(self, calls, *, access):
        results = []
        for call in calls:
            require_read(access, call.name)
            require_tool(self.tool_catalog, access, call.name)
            self.tools.append(call.name)
            if call.name == "get_schedule":
                value = await self.schedule.on_date(ScheduleQuery.model_validate(call.arguments))
            elif call.name == "get_weather":
                WeatherQuery.model_validate(call.arguments)
                city, _, country = self.city.partition(", ")
                value = WeatherCurrent(
                    place=PlaceSummary(
                        id=1,
                        name=city,
                        country=country,
                        country_code="RU",
                        region=None,
                        district=None,
                    ),
                    temperature_c=8,
                    weather_code=61,
                    wind_speed=22,
                    observed_at=self.now,
                )
            elif call.name == SEARCH_TOOL:
                query = MaterialQuery.model_validate(call.arguments)
                corpus = load_corpus()
                terms = set(query_terms(query.query))
                hits = [
                    hit
                    for hit in corpus.references
                    if terms.intersection(query_terms(f"{hit.title} {hit.excerpt}"))
                ]
                value = MaterialSearchResult(
                    version=corpus.catalog.version, hits=tuple(hits[: query.limit])
                )
            else:
                raise ToolDataError("unknown_tool")
            results.append(
                types.CallToolResult(content=[], structuredContent=value.model_dump(mode="json"))
            )
        return tuple(results)

    async def prepare_on(self, _, bot, update, user, text, requested_at, *, state=None):
        instant, timezone = normalize_time(requested_at, self.zone)
        if instant <= self.now:
            raise ToolDataError("reminder_past")
        self.prepared = True
        return Proposal(UUID(int=update + 1), text, instant, timezone, "pending")


def conditions(dataset, settings, routes_only):
    files = ("app/supervisor.py", "app/agent_contracts.py", "app/llm.py")
    if not routes_only:
        files += ("app/agent.py", "app/specialists.py", "app/model_output.py", "app/prompts.py")
    return {
        "dataset_sha256": hashlib.sha256(DATASET.read_bytes()).hexdigest(),
        "source_sha256": {
            file: hashlib.sha256((ROOT / file).read_bytes()).hexdigest() for file in files
        },
        "mode": "routes_only" if routes_only else "full",
        "model": settings.llm_model,
        "reasoning_effort": settings.llm_reasoning_effort,
        "temperature": ROUTING_TEMPERATURE,
        "max_output_tokens": settings.llm_max_output_tokens,
        "confidence_threshold": MIN_CONFIDENCE,
        **dataset["evaluation_context"],
    }


async def sample(client, boundary, number, case, *, routes_only):
    router = RecordedRouter(client)
    supervisor = RecordedSupervisor(router)
    session = EvaluationSession(boundary.zone, boundary.city)
    start = time.monotonic()
    client.calls.clear()
    reply = None
    try:
        if routes_only:
            request = AgentRequest(
                actor_id=1, text=case["query"], occurred_at=boundary.now, timezone=boundary.zone
            )
            await supervisor.assign(request, await session.history())
        else:
            agent = Agent(
                Dialogue(client, client.settings),
                boundary,
                boundary,
                clock=lambda: boundary.now,
                supervisor=supervisor,
            )
            reply = await agent.respond(session, RequestOwner(1, 1, number), case["query"])
    except LLMError:
        pass
    proposed = router.proposed
    decision = supervisor.assignment.decision if supervisor.assignment is not None else None
    return {
        "expected_target": case["expected_target"],
        "proposed_target": proposed.target if proposed else None,
        "actual_target": decision.target if decision else None,
        "confidence": proposed.confidence if proposed else None,
        "route_reason": decision.reason if decision else None,
        "route_correct": bool(
            decision and decision.target == case["expected_target"] and decision.reason != "invalid"
        ),
        "action": reply.decision.action if reply else None,
        "action_reason": reply.decision.reason if reply else None,
        "tools": boundary.tools,
        "resources": boundary.resources,
        "reminder_prepared": boundary.prepared,
        "duration_seconds": round(time.monotonic() - start, 3),
        "model_calls": client.calls.copy(),
    }


def checkpoint(output, dataset, metadata):
    cases = {}
    for case in dataset["cases"]:
        file = output / f"{case['id']}.json"
        if file.exists():
            cases[case["id"]] = json.loads(file.read_text())
    completed = [row for row in cases.values() if row["status"] == "complete"]
    result = {
        "conditions": metadata,
        "recorded": len(completed),
        "total": len(dataset["cases"]),
        "correct": sum(row["route_correct"] for row in completed),
        "cases": cases,
    }
    write_json(output / "summary.json", result)
    return result


async def run(args):
    settings = Settings.load(args.env_file, environ={})
    if settings.llm_base_url != PROVIDER or not args.model.endswith(":free"):
        raise SystemExit("Для этого эксперимента требуется бесплатная модель OpenRouter.")
    settings = replace(
        settings,
        llm_model=args.model,
        llm_max_output_tokens=MAX_TOKENS,
        llm_reasoning_effort="none",
    )
    dataset = json.loads(DATASET.read_text())
    metadata = conditions(dataset, settings, args.routes_only)
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    manifest = output / "conditions.json"
    if manifest.exists() and json.loads(manifest.read_text()) != metadata:
        raise SystemExit("Для изменившихся условий укажите новый каталог результатов.")
    write_json(manifest, metadata)
    unknown = set(args.case or ()) - {case["id"] for case in dataset["cases"]}
    if unknown:
        raise SystemExit("Указан отсутствующий ID запроса.")
    # Discovery runs independently with a credential-free MCP subprocess.
    catalog = (
        None
        if args.routes_only
        else await MCPTools(
            server_parameters(Settings(bot_token="fixture", postgres_password=""))
        ).catalog()
    )
    now = datetime.fromisoformat(metadata["now"])
    async with ClientSession() as session:
        client = EvaluationClient(settings, session)
        for number, case in enumerate(dataset["cases"], 1):
            name = case["id"]
            if args.case and name not in args.case:
                continue
            file = output / f"{name}.json"
            previous = json.loads(file.read_text()) if file.exists() else {}
            if previous.get("status") == "complete":
                if not args.retry_provider_errors or previous["actual_target"] is not None:
                    continue
            history = previous.pop("previous_attempts", [])
            if previous:
                history.append(previous)
            write_json(file, {"status": "in_progress", "previous_attempts": history})
            boundary = ControlledBoundaries(catalog, now, metadata["timezone"], metadata["city"])
            row = await sample(client, boundary, number, case, routes_only=args.routes_only)
            write_json(file, {"status": "complete", **row, "previous_attempts": history})
            checkpoint(output, dataset, metadata)
            print(name, row["actual_target"], row["confidence"], row["route_reason"], flush=True)
    artifact = checkpoint(output, dataset, metadata)
    print(
        f"correct={artifact['correct']}/{artifact['total']} recorded={artifact['recorded']}",
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--env-file", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--case", action="append")
    parser.add_argument("--routes-only", action="store_true")
    parser.add_argument("--retry-provider-errors", action="store_true")
    asyncio.run(run(parser.parse_args()))


if __name__ == "__main__":
    main()
