import asyncio
from dataclasses import dataclass, field
from time import monotonic

import asyncpg
from aiohttp import web

from app.storage import SCHEMA_CHECK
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
    initialized: bool = False
    polling_task: asyncio.Task | None = None
    polling: PollingMonitor = field(default_factory=PollingMonitor)
    worker: asyncio.Task | None = None
    llm: Observation = field(default_factory=Observation)
    delivery: Observation = field(default_factory=Observation)
    answer: Observation = field(default_factory=Observation)
    provider: Observation = field(default_factory=Observation)
    remaining: int | None = None
    daily_limit: int = 50


async def monitor_provider(state, settings, http):
    # Fixed trusted endpoint, no redirects and no paid generation on a health request.
    if settings.llm_base_url != "https://openrouter.ai/api/v1" or not settings.llm_api_key:
        return
    while True:
        try:
            async with http.get(
                settings.llm_base_url + "/key",
                headers={"Authorization": "Bearer " + settings.llm_api_key},
                allow_redirects=False,
                timeout=10,
            ) as response:
                if response.status != 200:
                    raise ValueError
                data = (await response.json())["data"]
                remaining = (data.get("free_model_daily_requests") or {}).get("remaining")
                state.remaining = remaining if type(remaining) is int else None
                state.provider.record("quota" if state.remaining == 0 else "ok")
        except Exception:
            state.provider.record("unavailable")
            state.remaining = None
        await asyncio.sleep(120)


async def health_result(state: HealthState, *, readiness=False):
    database_ok = False
    left = None
    cooldown = 0
    pending = None
    if state.pool is not None:
        try:
            async with asyncio.timeout(3):
                database_ok = await state.pool.fetchval(SCHEMA_CHECK, timeout=3) is True
                if database_ok and state.worker is not None and not readiness:
                    row = await state.pool.fetchrow(
                        """
                        SELECT
                          (SELECT count(*) FROM lab1_calls
                           WHERE at_time>=date_trunc('day',now(),'UTC')) AS used,
                          (SELECT count(*) FROM lab1_inbox
                           WHERE state NOT IN ('failed','done')) AS pending,
                          (SELECT ceil(extract(epoch FROM until_time-now()))::int
                           FROM lab1_cooldown WHERE until_time>now()) AS wait_seconds
                        """
                    )
                    left = max(0, state.daily_limit - row["used"])
                    pending = row["pending"]
                    cooldown = row["wait_seconds"] or 0
        except Exception:
            database_ok = False
    polling = "stopped"
    if state.polling_task is not None and not state.polling_task.done():
        polling = "running" if state.polling.available else "unavailable"
    workers_ok = state.worker is not None and not state.worker.done()
    ready = state.initialized and polling == "running" and database_ok and workers_ok
    body = {
        "status": "ok" if ready else "not_ready",
        "database": "ok" if database_ok else "unavailable",
        "polling": polling,
        "workers": "running" if workers_ok else "stopped",
    }
    if not readiness:
        llm = state.llm.snapshot()
        delivery = state.delivery.snapshot()
        provider = state.provider.snapshot()
        body.update(
            llm=llm,
            delivery=delivery,
            answer=state.answer.snapshot(),
            last_answer_seconds_ago=state.answer.age(),
            provider_key=provider,
            last_generation_seconds_ago=state.llm.age(),
            last_delivery_seconds_ago=state.delivery.age(),
            provider_remaining_at_check=state.remaining,
            local_daily_remaining=left,
            cooldown_seconds=cooldown,
            pending=pending,
        )
        if ready:
            if (
                provider not in ("unknown", "ok")
                or left == 0
                or cooldown
                or llm not in ("unknown", "ok", "stale")
                or delivery not in ("unknown", "ok", "stale")
                or state.answer.snapshot() == "failed"
            ):
                body["status"] = "degraded"
            elif llm != "ok" or delivery != "ok" or state.answer.snapshot() != "ok":
                body["status"] = "unverified"
    return (200 if body["status"] == "ok" else 503), body


async def start_health_server(state: HealthState, port: int, *, container=False) -> web.AppRunner:
    async def health(request):
        status, body = await health_result(state, readiness=request.path == "/ready")
        return web.json_response(body, status=status)

    app = web.Application()
    app.router.add_get("/ready", health)
    app.router.add_get("/health", health)
    runner = web.AppRunner(app)
    await runner.setup()
    try:
        await web.TCPSite(runner, "0.0.0.0" if container else "127.0.0.1", port).start()
    except BaseException:
        await runner.cleanup()
        raise
    return runner
