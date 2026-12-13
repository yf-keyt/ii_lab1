import asyncio
from unittest.mock import AsyncMock

import asyncpg
import pytest

from app.config import ConfigError, Settings
from app.tracing import MAX_SPANS, PRUNE_LIMIT, TraceStore, span, trace_ids


@pytest.mark.parametrize("value", ["0", "91", "nan"])
def test_trace_retention_rejects_bad_config(value, tmp_path):
    with pytest.raises(ConfigError, match="TRACE_RETENTION_DAYS"):
        Settings.load(
            tmp_path / ".env",
            environ={
                "BOT_TOKEN": "123456789:ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijk",
                "POSTGRES_PASSWORD": "fake",
                "TRACE_RETENTION_DAYS": value,
            },
            require_llm=False,
        )


async def test_context_isolated_and_spans_bounded_with_only_allowed_metadata(monkeypatch):
    store = TraceStore(None, 1)
    write = AsyncMock()
    monkeypatch.setattr(store, "_write", write)

    async def record(actor):
        async with store.record(None, 100, actor) as root:
            ids = trace_ids()
            for _ in range(MAX_SPANS + 1):
                with span(
                    "llm", "complete", model="https://secret?key=private", tool="raw-tool"
                ) as event:
                    event.usage({"prompt_tokens": 0, "completion_tokens": True})
                    event.fail("RAW_PASSWORD")
                    await asyncio.sleep(0)
                    assert trace_ids() == ids
            assert root.parent_span_id is None
            return ids

    first, second = await asyncio.gather(record(41), record(42))
    assert first["request_id"] != second["request_id"] and first["trace_id"] != second["trace_id"]
    assert trace_ids() == {}
    for call in write.await_args_list:
        trace = call.args[1]
        assert len(trace.spans) == MAX_SPANS
        for item in trace.spans[1:]:
            assert item.parent_span_id == trace.spans[0].span_id
            assert item.input_tokens == 0 and item.output_tokens is None
            assert item.error_code == "internal" and item.tool is None and item.model is None


async def test_cancelled_trace_and_write_failure_do_not_leak_or_replace_cancellation(
    monkeypatch, caplog
):
    store = TraceStore(None, 14)
    write = AsyncMock(side_effect=asyncpg.PostgresError("PRIVATE_DB_ERROR"))
    monkeypatch.setattr(store, "_write", write)
    with pytest.raises(asyncio.CancelledError):
        async with store.record(None, 100, 41):
            with span("knowledge", "answer"):
                raise asyncio.CancelledError
    assert [item.status for item in write.call_args.args[1].spans] == ["cancelled", "cancelled"]
    assert "trace_write_failed" in caplog.text and "PRIVATE_DB_ERROR" not in caplog.text
    assert trace_ids() == {}


async def test_prune_processes_full_batches_until_queue_drains(monkeypatch):
    store = TraceStore(None, 90)
    prune = AsyncMock(side_effect=[PRUNE_LIMIT, PRUNE_LIMIT, 1])
    monkeypatch.setattr(store, "prune", prune)
    await store.prune_batches()
    assert prune.await_count == 3
