import json
from datetime import datetime
from unittest.mock import AsyncMock

from app.config import Settings
from app.llm import LLMError, ToolCall, ToolCallCompletion
from app.mcp_client import Catalog
from app.mcp_server import MATERIALS_RESOURCE, TOOLS, WEEK_RESOURCE
from app.schedule import WEEK_URI
from scripts import evaluate_lab3 as evaluator


def boundaries():
    return evaluator.ControlledBoundaries(
        Catalog(TOOLS, (WEEK_RESOURCE, MATERIALS_RESOURCE)),
        datetime.fromisoformat("2026-10-12T09:00:00+03:00"),
        "Europe/Moscow",
        "Санкт-Петербург, Россия",
    )


async def test_full_sample_uses_working_router_and_records_resource_without_answer_labels():
    settings = Settings(bot_token="fixture", postgres_password="fixture")
    client = evaluator.EvaluationClient(settings, None)
    client._complete = AsyncMock(
        return_value=ToolCallCompletion(
            (
                ToolCall(
                    "test",
                    "select_route",
                    {"target": "schedule", "reason": "week", "confidence": 0.9},
                ),
            ),
            None,
            {"prompt_tokens": 0, "completion_tokens": 9},
        )
    )
    case = {"query": "Расписание на неделю.", "expected_target": "SECRET_TEST_LABEL"}
    row = await evaluator.sample(client, boundaries(), 1, case, routes_only=False)
    assert row["actual_target"] == "schedule" and not row["route_correct"]
    assert row["resources"] == [WEEK_URI] and row["tools"] == []
    assert "SECRET_TEST_LABEL" not in repr(client._complete.call_args)
    assert row["model_calls"] == [
        {"stage": "router", "error": None, "usage": {"prompt_tokens": 0, "completion_tokens": 9}}
    ]


async def test_route_only_records_provider_failure_and_does_not_count_it_as_clarification():
    client = evaluator.EvaluationClient(
        Settings(bot_token="fixture", postgres_password="fixture"), None
    )
    client._complete = AsyncMock(side_effect=LLMError("quota"))
    row = await evaluator.sample(
        client,
        boundaries(),
        1,
        {"query": "Сделай что-нибудь.", "expected_target": "clarify"},
        routes_only=True,
    )
    assert row["actual_target"] is None and not row["route_correct"]
    assert row["model_calls"] == [{"stage": "router", "error": "quota", "usage": None}]
    assert row["action"] is None and row["tools"] == [] and row["resources"] == []


def test_checkpoint_retains_unfinished_rows_and_uses_fixed_denominator(tmp_path):
    dataset = {"cases": [{"id": "a"}, {"id": "b"}, {"id": "c"}]}
    first = {"status": "in_progress", "previous_attempts": []}
    second = {"status": "complete", "route_correct": True}
    evaluator.write_json(tmp_path / "a.json", first)
    evaluator.write_json(tmp_path / "b.json", second)
    metadata = {"dataset_sha256": "fixture"}
    summary = evaluator.checkpoint(tmp_path, dataset, metadata)
    assert (summary["recorded"], summary["correct"], summary["total"]) == (1, 1, 3)
    assert summary["cases"] == {"a": first, "b": second}
    assert json.loads((tmp_path / "summary.json").read_text()) == summary
