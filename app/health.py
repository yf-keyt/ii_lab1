import asyncio
from dataclasses import dataclass, field
from time import monotonic

import asyncpg
from aiohttp import web

from app.migrate import MIGRATION_FILES, SCHEMA_CHECK
from app.telegram import PollingMonitor


@dataclass
class Observation:
    status: str = "unknown"
    at: float | None = None
    last_ok: float | None = None

    def record(self, status):
        self.status = status
        self.at = monotonic()
        if status == "ok":
            self.last_ok = self.at

    def snapshot(self):
        if self.at is not None and monotonic() - self.at > 900:
            return "stale"
        return self.status

    def age(self):
        return None if self.last_ok is None else int(monotonic() - self.last_ok)


@dataclass
class HealthState:
    pool: asyncpg.Pool | None = None
    bot_id: int | None = None
    notifications: asyncio.Task | None = None
    initialized: bool = False
    polling_task: asyncio.Task | None = None
    polling: PollingMonitor = field(default_factory=PollingMonitor)
    worker: asyncio.Task | None = None
    llm: Observation = field(default_factory=Observation)
    delivery: Observation = field(default_factory=Observation)
    answer: Observation = field(default_factory=Observation)
    mcp: Observation = field(default_factory=Observation)


async def health_result(state: HealthState, *, readiness=False):
    queue = {}
    database_ok = False
    if state.pool is not None:
        try:
            async with asyncio.timeout(3):
                database_ok = (
                    await state.pool.fetchval(SCHEMA_CHECK, len(MIGRATION_FILES), timeout=3) is True
                )
                if database_ok and not readiness and state.bot_id is not None:
                    queue = dict(
                        await state.pool.fetchrow(
                            """SELECT count(*) FILTER(WHERE state <> 'failed') AS pending_replies,
                        count(*) FILTER(WHERE state='failed'
                          AND created>now()-interval '24 hours') AS retryable_replies
                        FROM delivery_jobs WHERE bot_id=$1 AND state<>'done'""",
                            state.bot_id,
                        )
                    )
        except Exception:
            database_ok = False
    polling = "stopped"
    if state.polling_task is not None and not state.polling_task.done():
        polling = "running" if state.polling.available else "unavailable"
    workers_ok = state.worker is not None and not state.worker.done()
    notifications_ok = state.notifications is not None and not state.notifications.done()
    ready = (
        notifications_ok
        and state.initialized
        and database_ok
        and workers_ok
        and polling == "running"
    )
    body = {
        "status": "ok" if ready else "not_ready",
        "database": "ok" if database_ok else "unavailable",
        "polling": polling,
        "notifications": "running" if notifications_ok else "stopped",
        "workers": "running" if workers_ok else "stopped",
    }
    if not readiness:
        checks = {
            "llm": state.llm,
            "mcp": state.mcp,
            "delivery": state.delivery,
            "answer": state.answer,
        }
        statuses = {name: observation.snapshot() for name, observation in checks.items()}
        body.update(queue)
        body.update(statuses)
        body.update({f"last_{name}_seconds_ago": obs.age() for name, obs in checks.items()})
        if ready:
            if queue.get("retryable_replies") or any(
                status not in {"ok", "unknown", "stale"} for status in statuses.values()
            ):
                body["status"] = "degraded"
            elif any(status != "ok" for status in statuses.values()):
                body["status"] = "unverified"
    return (200 if body["status"] == "ok" else 503), body


async def start_health_server(state: HealthState, port: int) -> web.AppRunner:
    async def health(request: web.Request) -> web.Response:
        status, body = await health_result(state, readiness=request.path == "/ready")
        return web.json_response(body, status=status)

    app = web.Application()
    app.router.add_get("/health", health)
    app.router.add_get("/ready", health)
    runner = web.AppRunner(app)
    await runner.setup()
    try:
        # Docker HEALTHCHECK выполняется внутри контейнера, внешний порт не нужен.
        await web.TCPSite(runner, "127.0.0.1", port).start()
    except BaseException:
        await runner.cleanup()
        raise
    return runner
