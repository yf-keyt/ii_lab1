import json
from datetime import datetime
from uuid import UUID

import pytest

from app.agent_mcp import ReadCall
from app.tool_contracts import ToolDataError
from scripts.evaluate_lab2 import EvaluationBoundaries, write_json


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
