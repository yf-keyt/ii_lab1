"""Ограниченная трассировка запроса в PostgreSQL."""

import asyncio
import logging
import re
import time
from collections.abc import AsyncIterator, Iterator, Mapping
from contextlib import asynccontextmanager, contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from typing import Literal
from uuid import UUID, uuid4

import asyncpg

from app.tool_contracts import ERROR_MESSAGES, ToolDataError

logger = logging.getLogger(__name__)
Status = Literal["success", "clarify", "not_found", "failed", "cancelled"]
Component = Literal[
    "assistant",
    "supervisor",
    "router",
    "dialogue",
    "schedule",
    "knowledge",
    "lifestyle",
    "llm",
    "mcp",
]
Operation = Literal[
    "request", "route", "answer", "classify", "complete", "discover", "call_tool", "read_resource"
]
TOOLS = frozenset({"get_schedule", "get_weather", "search_materials", "add_reminder"})
SAFE_ERRORS = frozenset(ERROR_MESSAGES) | {
    "internal",
    "long",
    "invalid",
    "timeout",
    "quota",
    "unavailable",
    "limit",
    "llm_invalid",
    "llm_timeout",
    "llm_quota",
    "llm_unavailable",
}
DB_ERRORS = (asyncpg.PostgresError, asyncpg.InterfaceError, OSError, TimeoutError)
MAX_SPANS = 64
PRUNE_LIMIT = 1000
PRUNE_INTERVAL = 3600
_MODEL = re.compile(r"[A-Za-z0-9][A-Za-z0-9._:/-]{0,127}")


@dataclass
class Span:
    component: Component
    operation: Operation
    span_id: UUID = field(default_factory=uuid4)
    parent_span_id: UUID | None = None
    started_at: datetime = field(default_factory=lambda: datetime.now(UTC))
    duration_ms: int = 0
    status: Status = "success"
    tool: str | None = None
    model: str | None = None
    input_tokens: int | None = None
    output_tokens: int | None = None
    error_code: str | None = None

    def fail(self, code: str) -> None:
        self.status = "failed"
        self.error_code = code if isinstance(code, str) and code in SAFE_ERRORS else "internal"

    def usage(self, metadata: Mapping[str, int]) -> None:
        self.input_tokens = _tokens(metadata.get("prompt_tokens"))
        self.output_tokens = _tokens(metadata.get("completion_tokens"))


def _tokens(value: int | None) -> int | None:
    return value if type(value) is int and 0 <= value < 2**63 else None


@dataclass
class Trace:
    bot_id: int
    actor_id: int
    trace_id: UUID = field(default_factory=uuid4)
    request_id: UUID = field(default_factory=uuid4)
    spans: list[Span] = field(default_factory=list)


_CURRENT: ContextVar[Trace | None] = ContextVar("current_request_trace", default=None)
_PARENT: ContextVar[UUID | None] = ContextVar("current_parent_span", default=None)


def trace_ids() -> dict[str, UUID]:
    trace = _CURRENT.get()
    return {"trace_id": trace.trace_id, "request_id": trace.request_id} if trace else {}


@contextmanager
def span(
    component: Component, operation: Operation, *, tool: str | None = None, model: str | None = None
) -> Iterator[Span]:
    trace = _CURRENT.get()
    item = Span(
        component,
        operation,
        parent_span_id=_PARENT.get(),
        tool=tool if tool in TOOLS else None,
        model=model if model and _MODEL.fullmatch(model) else None,
    )
    saved = trace is not None and len(trace.spans) < MAX_SPANS
    if saved:
        trace.spans.append(item)
    token = _PARENT.set(item.span_id) if saved else None
    start = time.monotonic_ns()
    try:
        yield item
    except asyncio.CancelledError:
        item.status = "cancelled"
        raise
    except Exception as exc:
        if item.status != "failed":
            item.fail(exc.code if isinstance(exc, ToolDataError) else "internal")
        raise
    finally:
        item.duration_ms = (time.monotonic_ns() - start) // 1_000_000
        if token is not None:
            _PARENT.reset(token)


class TraceStore:
    def __init__(self, pool: asyncpg.Pool, retention_days: int):
        self.pool = pool
        self.retention = timedelta(days=retention_days)

    @asynccontextmanager
    async def record(
        self, connection: asyncpg.Connection, bot_id: int, actor_id: int
    ) -> AsyncIterator[Span]:
        current = Trace(bot_id, actor_id)
        token = _CURRENT.set(current)
        parent = _PARENT.set(None)
        try:
            with span("assistant", "request") as root:
                yield root
        finally:
            _CURRENT.reset(token)
            _PARENT.reset(parent)
            try:
                async with asyncio.timeout(2):
                    await self._write(connection, current)
            except DB_ERRORS:
                logger.warning("trace_write_failed")

    async def _write(self, connection: asyncpg.Connection, trace: Trace) -> None:
        root = trace.spans[0]
        async with connection.transaction():
            await connection.execute(
                """
                INSERT INTO traces(trace_id, request_id, bot_id, actor_id, started_at, status)
                VALUES ($1,$2,$3,$4,$5,$6)
                """,
                trace.trace_id,
                trace.request_id,
                trace.bot_id,
                trace.actor_id,
                root.started_at,
                root.status,
            )
            await connection.executemany(
                """
                INSERT INTO spans(trace_id, span_id, parent_span_id, position, component,
                    operation, started_at, duration_ms, status, tool_name, model_name,
                    input_tokens, output_tokens, error_code)
                VALUES ($1,$2,$3,$4,$5,$6,$7,$8,$9,$10,$11,$12,$13,$14)
                """,
                [
                    (
                        trace.trace_id,
                        item.span_id,
                        item.parent_span_id,
                        position,
                        item.component,
                        item.operation,
                        item.started_at,
                        item.duration_ms,
                        item.status,
                        item.tool,
                        item.model,
                        item.input_tokens,
                        item.output_tokens,
                        item.error_code,
                    )
                    for position, item in enumerate(trace.spans)
                ],
            )

    async def read(self, bot_id: int, actor_id: int, trace_id: UUID | None):
        return await self.pool.fetch(
            """
            WITH selected AS (
                SELECT trace_id, started_at, status FROM traces
                WHERE bot_id = $1 AND actor_id = $2 AND ($3::uuid IS NULL OR trace_id = $3)
                    AND started_at >= clock_timestamp() - $4::interval
                ORDER BY started_at DESC, trace_id DESC LIMIT 1
            )
            SELECT spans.*, selected.started_at AS trace_start, selected.status AS trace_status
            FROM selected JOIN spans USING (trace_id)
            ORDER BY spans.position
            """,
            bot_id,
            actor_id,
            trace_id,
            self.retention,
        )

    async def prune(self) -> int:
        return await self.pool.fetchval(
            """
            WITH expired AS (
                SELECT trace_id FROM traces WHERE started_at < clock_timestamp() - $1::interval
                ORDER BY started_at, trace_id LIMIT $2 FOR UPDATE SKIP LOCKED
            ), deleted AS (
                DELETE FROM traces USING expired WHERE traces.trace_id = expired.trace_id
                RETURNING traces.trace_id
            )
            SELECT count(*) FROM deleted
            """,
            self.retention,
            PRUNE_LIMIT,
        )

    async def prune_batches(self) -> None:
        while await self.prune() == PRUNE_LIMIT:
            continue
