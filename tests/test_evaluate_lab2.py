import json
from datetime import datetime
from uuid import UUID

import pytest

from app.access_policy import LAB2_ACCESS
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
    (result,) = await bounds.read(
        (ReadCall("get_schedule", {"date": "2026-10-12"}),), access=LAB2_ACCESS
    )
    assert bounds.action == "get_schedule"
    assert bounds.arguments == {"date": "2026-10-12"}
    assert result.structured_content["lessons"] == []

    artifact = tmp_path / "результат.json"
    write_json(artifact, {"first": 1})
    write_json(artifact, {"second": 2})
    assert json.loads(artifact.read_bytes()) == {"second": 2}
    assert sorted(tmp_path.iterdir()) == [artifact]
