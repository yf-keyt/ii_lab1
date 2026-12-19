"""Явный эксперимент с внешней LLM и фиксированным временем."""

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

from app.agent import Agent
from app.agent_audit import RequestOwner
from app.agent_mcp import MCPTools, server_parameters
from app.config import Settings
from app.dialogue import Dialogue
from app.llm import LLMClient, LLMError, ToolCallCompletion
from app.reminder_time import normalize_time
from app.reminders import Proposal
from app.storage import Preferences
from app.tool_contracts import ToolDataError

ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "docs/evaluation/lab2-routing.json"


def write_json(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def source_fingerprint(root):
    """Include the MCP schemas and the evaluator, as well as the agent."""
    digest = hashlib.sha256()
    files = [
        *root.glob("app/**/*.py"),
        *root.glob("app/**/*.sql"),
        root / "scripts/evaluate_lab2.py",
        root / "constraints.txt",
        root / "requirements.txt",
    ]
    for path in sorted(files):
        digest.update(path.relative_to(root).as_posix().encode())
        digest.update(b"\0")
        digest.update(hashlib.sha256(path.read_bytes()).digest())
    return digest.hexdigest()


def begin_attempt(artifact, name, output):
    in_flight = artifact.setdefault("in_flight", {})
    if name in in_flight:
        artifact.setdefault("interrupted_attempts", {}).setdefault(name, []).append(in_flight[name])
    attempt = {"requests_started": 0}
    in_flight[name] = attempt
    write_json(output, artifact)
    return attempt


def record_request(attempt, artifact, output):
    attempt["requests_started"] += 1
    write_json(output, artifact)


class EvaluationBoundaries:
    def __init__(self, catalog, now, zone):
        self.tool_catalog = catalog
        self.now = now
        self.zone = zone
        self.action = None
        self.arguments = {}

    async def catalog(self):
        return self.tool_catalog

    async def read(self, calls):
        self.action = calls[0].name if len(calls) == 1 else "multiple"
        self.arguments = calls[0].arguments if len(calls) == 1 else {}
        return tuple(
            types.CallToolResult(
                content=[],
                structuredContent=(
                    {"status": "not_found", "source": "Open-Meteo"}
                    if call.name == "get_weather"
                    else {
                        "status": "ok",
                        "source": "Фикстура",
                        "timezone": self.zone,
                        "date": call.arguments["date"],
                        "lessons": [],
                    }
                ),
            )
            for call in calls
        )

    async def prepare_on(self, _, bot, update, user, text, requested_at, *, state=None):
        moment, zone = normalize_time(requested_at, self.zone)
        if moment <= self.now:
            raise ToolDataError("reminder_past")
        self.action = "add_reminder"
        self.arguments = {
            "text": text,
            "remind_at": moment.astimezone(self.now.tzinfo).isoformat(),
        }
        return Proposal(UUID(int=update + 1), text, moment, zone, "pending")


class EvaluationSession:
    def __init__(self, zone):
        self.connection = AsyncMock()
        self.connection.transaction = MagicMock(return_value=AsyncMock())
        self.connection.fetchrow.return_value = {
            "timezone": zone,
            "timezone_revision": 0,
            "update_id": None,
        }

    async def preferences(self):
        return Preferences("study", 0.3)

    async def history(self):
        return []

    async def save_turn(self, *_):
        pass


class EvaluatedClient(LLMClient):
    def __init__(self, settings, session, limit, next_call, on_request):
        super().__init__(settings, session)
        self.limit = limit
        self.next_call = next_call
        self.on_request = on_request
        self.proposals = []
        self.usage = []

    async def complete_with_tools(self, messages, temperature, tools, *, force_tool=None):
        async with self.limit:
            await asyncio.sleep(max(0, self.next_call[0] - time.monotonic()))
            self.next_call[0] = time.monotonic() + 3.25
        self.on_request()
        response = await super().complete_with_tools(
            messages, temperature, tools, force_tool=force_tool
        )
        self.usage.append(response.usage)
        if tools and not force_tool and isinstance(response, ToolCallCompletion):
            self.proposals.extend(
                {"name": call.name, "arguments": call.arguments} for call in response.calls
            )
        return response


async def run(args):
    settings = Settings.load(args.env_file, environ={})
    if settings.llm_base_url != "https://openrouter.ai/api/v1" or not settings.llm_model.endswith(
        ":free"
    ):
        raise SystemExit("Требуется бесплатная модель OpenRouter.")
    settings = replace(settings, llm_max_output_tokens=1024)
    raw = DATASET.read_bytes()
    dataset = json.loads(raw)
    metadata = {
        "dataset_sha256": hashlib.sha256(raw).hexdigest(),
        "agent_sha256": hashlib.sha256((ROOT / "app/agent.py").read_bytes()).hexdigest(),
        "source_sha256": source_fingerprint(ROOT),
        "provider": "OpenRouter",
        "model": settings.llm_model,
        "max_output_tokens": settings.llm_max_output_tokens,
        "reasoning_effort": settings.llm_reasoning_effort,
        "timeout_seconds": settings.llm_timeout,
        "history_max_tokens": settings.history_max_tokens,
        "history_max_messages": settings.history_max_messages,
        "schedule_timezone": settings.schedule_timezone,
        "temperature": 0.3,
        **dataset["evaluation_context"],
    }
    output = args.output
    output.parent.mkdir(parents=True, exist_ok=True)
    artifact = (
        json.loads(output.read_text()) if output.exists() else {"conditions": metadata, "cases": {}}
    )
    if artifact["conditions"] != metadata:
        raise SystemExit("Для изменившихся условий создайте новый файл результатов.")
    write_json(output, artifact)
    zone = metadata["timezone"]
    now = datetime.fromisoformat(metadata["now"])
    catalog = await MCPTools(server_parameters(settings)).catalog()
    limiter = asyncio.Lock()
    semaphore = asyncio.Semaphore(3)
    next_call = [0.0]
    async with ClientSession() as http:

        async def sample(number, case):
            name = case["id"]
            prior = artifact["cases"].get(name)
            if args.case and name not in args.case:
                return
            if prior and not (args.retry_provider_errors and prior["provider_error"]):
                return
            async with semaphore:
                boundary = EvaluationBoundaries(catalog, now, zone)
                attempt = begin_attempt(artifact, name, output)
                llm = EvaluatedClient(
                    settings,
                    http,
                    limiter,
                    next_call,
                    lambda: record_request(attempt, artifact, output),
                )
                agent = Agent(Dialogue(llm, settings), boundary, boundary, clock=lambda: now)
                started = time.monotonic()
                error = None
                try:
                    reply = await agent.respond(
                        EvaluationSession(zone), RequestOwner(1, 1, number), case["query"]
                    )
                    action = boundary.action or reply.decision.action
                    reason = reply.decision.reason
                except LLMError as exc:
                    action, reason, error = "error", f"llm_{exc.kind}", exc.kind
                arguments = boundary.arguments
                expected = case["expected_action"]
                ok = action == expected
                row = {
                    "query": case["query"],
                    "expected_action": expected,
                    "actual_action": action,
                    "action_correct": ok,
                    "expected_arguments": case["expected_arguments"],
                    "actual_arguments": arguments,
                    "arguments_correct": (
                        ok and arguments == case["expected_arguments"]
                        if case["expected_arguments"]
                        else None
                    ),
                    "reason": reason,
                    "provider_error": error,
                    "proposed_calls": llm.proposals,
                    "duration_seconds": round(time.monotonic() - started, 3),
                    "requests_started": attempt["requests_started"],
                    "usage": llm.usage,
                }
                if prior:
                    row["previous_attempts"] = [
                        *prior.get("previous_attempts", []),
                        {key: value for key, value in prior.items() if key != "previous_attempts"},
                    ]
                artifact["cases"][name] = row
                del artifact["in_flight"][name]
                write_json(output, artifact)
                print(name, action, reason, row["arguments_correct"], flush=True)

        await asyncio.gather(*(sample(n, c) for n, c in enumerate(dataset["cases"], 1)))
    rows = artifact["cases"].values()
    print(
        f"actions={sum(row['action_correct'] for row in rows)}/12 "
        f"arguments={sum(row['arguments_correct'] is True for row in rows)}/9 "
        f"recorded={len(artifact['cases'])}/12",
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--env-file", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--case", action="append")
    parser.add_argument("--retry-provider-errors", action="store_true")
    asyncio.run(run(parser.parse_args()))


if __name__ == "__main__":
    main()
