import json
from datetime import datetime
from uuid import UUID

import pytest

from app.agent_mcp import ReadCall
from app.tool_contracts import ToolDataError
from scripts.evaluate_lab2 import (
    EvaluationBoundaries,
    begin_attempt,
    record_request,
    source_fingerprint,
    write_json,
)


async def test_evaluator_freezes_validation_time_without_database_or_provider_calls():
    now = datetime.fromisoformat("2026-10-12T09:00:00+03:00")
    bounds = EvaluationBoundaries(None, now, "Europe/Moscow")
    with pytest.raises(ToolDataError, match="в будущем"):
        await bounds.prepare_on(None, 1, 1, 1, "отправить отчёт", "2026-10-12T09:00")
    assert bounds.action is None

    proposal = await bounds.prepare_on(None, 1, 1, 1, "отправить отчёт", "2026-10-13T18:30")
    assert proposal.id == UUID(int=2)
    assert proposal.state == "pending"
    assert bounds.arguments == {
        "text": "отправить отчёт",
        "remind_at": "2026-10-13T18:30:00+03:00",
    }
    assert bounds.action == "add_reminder"


async def test_evaluator_records_validated_mcp_arguments_and_replaces_evidence_atomically(tmp_path):
    now = datetime.fromisoformat("2026-10-12T09:00:00+03:00")
    bounds = EvaluationBoundaries(None, now, "Europe/Moscow")
    (result,) = await bounds.read((ReadCall("get_schedule", {"date": "2026-10-12"}),))
    assert bounds.action == "get_schedule"
    assert bounds.arguments == {"date": "2026-10-12"}
    assert result.structured_content["lessons"] == []

    artifact = tmp_path / "результат.json"
    write_json(artifact, {"first": 1})
    write_json(artifact, {"second": 2})
    assert json.loads(artifact.read_bytes()) == {"second": 2}
    assert sorted(tmp_path.iterdir()) == [artifact]


def test_experiment_resume_retains_interrupted_attempt_count(tmp_path):
    path = tmp_path / "run.json"
    artifact = {"conditions": {}, "cases": {"done": {"action_correct": True}}}
    attempt = begin_attempt(artifact, "weather_1", path)
    record_request(attempt, artifact, path)
    record_request(attempt, artifact, path)
    restored = json.loads(path.read_bytes())
    second = begin_attempt(restored, "weather_1", path)
    assert second["requests_started"] == 0
    assert restored["cases"] == artifact["cases"]
    assert restored["interrupted_attempts"]["weather_1"] == [{"requests_started": 2}]


def test_source_fingerprint_changes_when_tool_schema_changes(tmp_path):
    (tmp_path / "app").mkdir()
    (tmp_path / "scripts").mkdir()
    (tmp_path / "scripts/evaluate_lab2.py").write_text("evaluation")
    (tmp_path / "constraints.txt").write_text("dependency==1")
    (tmp_path / "requirements.txt").write_text("dependency")
    server = tmp_path / "app/mcp_server.py"
    server.write_text("schema v1")
    before = source_fingerprint(tmp_path)
    server.write_text("schema v2")
    assert before != source_fingerprint(tmp_path)


@pytest.fixture(scope="module")
def archived_cases():
    from pathlib import Path

    directory = Path(__file__).resolve().parents[1] / "docs/evaluation"
    dataset = json.loads((directory / "lab2-routing.json").read_bytes())
    recording = json.loads((directory / "lab2-run-2026-12-10.json").read_bytes())
    assert len(recording["cases"]) == len(dataset["cases"]) == 12
    return dataset, recording


@pytest.mark.parametrize("index", range(12))
async def test_replay_archived_calls_against_new_policy_without_live_llm(archived_cases, index):
    """Replay the recorded calls. Text responses were not retained, so we stub those."""
    from unittest.mock import AsyncMock

    from app.agent import Agent
    from app.agent_audit import RequestOwner
    from app.config import Settings
    from app.dialogue import Dialogue
    from app.llm import Completion, LLMClient, ToolCall, ToolCallCompletion
    from app.mcp_client import Catalog
    from app.mcp_server import TOOLS
    from scripts.evaluate_lab2 import EvaluationSession

    dataset, recording = archived_cases
    case = dataset["cases"][index]
    record = recording["cases"][case["id"]]
    now = datetime.fromisoformat(recording["conditions"]["now"])
    zone = recording["conditions"]["timezone"]
    boundary = EvaluationBoundaries(Catalog(TOOLS, ()), now, zone)
    llm = AsyncMock(spec=LLMClient)
    settings = Settings(bot_token="synthetic", postgres_password="fake")
    agent = Agent(Dialogue(llm, settings), boundary, boundary, clock=lambda: now)
    proposed = tuple(
        ToolCall(str(n), c["name"], c["arguments"]) for n, c in enumerate(record["proposed_calls"])
    )
    # The historical recording predates the independent semantic check.
    # Replay model arguments, never the evaluator's expected values.
    if proposed and proposed[0].name == "get_schedule":
        llm.structured_arguments.return_value = {"dates": [c.arguments["date"] for c in proposed]}
    elif proposed and proposed[0].name == "add_reminder":
        llm.structured_arguments.return_value = {
            "kind": "local",
            "local_time": proposed[0].arguments["remind_at"],
        }
    else:
        llm.structured_arguments.return_value = {
            "kind": "question" if record["actual_action"] == "clarify" else "ordinary"
        }
    if proposed:
        llm.complete_with_tools.side_effect = [
            ToolCallCompletion(proposed, None, {}),
            Completion('{"order":"original"}', {}, "stop"),
        ]
    else:
        llm.complete_with_tools.return_value = Completion(
            json.dumps({"action": record["actual_action"], "message": "Учебный пример"}), {}, "stop"
        )
    answer = await agent.respond(EvaluationSession(zone), RequestOwner(1, 1, index), case["query"])
    assert (boundary.action or answer.decision.action) == case["expected_action"]
    assert boundary.arguments == case["expected_arguments"]
