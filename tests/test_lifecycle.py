import asyncio
from time import monotonic
from unittest.mock import AsyncMock, MagicMock, Mock

import pytest
from aiogram.exceptions import TelegramNetworkError
from aiogram.methods import GetMe, GetUpdates, GetWebhookInfo
from aiogram.types import User, WebhookInfo
from aiohttp import ClientSession

from app.config import Settings
from app.health import HealthState, health_result, start_health_server
from app.telegram import POLL_HEALTH_GRACE, POLL_REQUEST_TIMEOUT, PollingMonitor, create_bot


@pytest.mark.parametrize("release", [True, False])
async def test_shutdown_allows_commit_and_cancels_only_after_deadline(release):
    from app.lifecycle import drain

    event = asyncio.Event()
    inbox = Mock()
    if release:
        inbox.stop.side_effect = event.set
    worker = asyncio.create_task(event.wait())
    await drain(inbox, worker, 1 if release else 0.01)
    inbox.stop.assert_called_once()
    assert worker.done()
    assert worker.cancelled() is not release


async def test_http_health_returns_503_then_200(unused_tcp_port):
    # Arrange
    pool = Mock(fetchval=AsyncMock(return_value=True))
    state = HealthState(pool=pool)
    runner = await start_health_server(state, unused_tcp_port)
    task = asyncio.create_task(asyncio.Event().wait())
    try:
        async with ClientSession() as session:
            # Act / Assert
            async with session.get(f"http://127.0.0.1:{unused_tcp_port}/ready") as response:
                assert response.status == 503
            state.initialized, state.polling_task = True, task
            state.polling.last_success_at = monotonic()
            assert (await health_result(state, readiness=True))[0] == 503
            state.worker = task
            async with session.get(f"http://127.0.0.1:{unused_tcp_port}/ready") as response:
                assert response.status == 200
                assert await response.json() == {
                    "status": "ok",
                    "database": "ok",
                    "polling": "running",
                    "workers": "running",
                }
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        await runner.cleanup()


async def test_http_health_tracks_real_dispatcher_polling_failure_and_recovery(
    monkeypatch, unused_tcp_port
):
    from app import __main__ as application

    settings = Settings(
        bot_token="123456789:ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijk",
        postgres_password="unused",
        health_port=unused_tcp_port,
    )
    bot = create_bot(settings)
    polls = asyncio.Queue()
    pool = Mock(close=AsyncMock(), fetchval=AsyncMock(return_value=True))
    guard = MagicMock(fetchval=AsyncMock(return_value=True), is_closed=Mock(return_value=False))
    pool.acquire.return_value = MagicMock()
    pool.acquire.return_value.__aenter__.return_value = guard
    monkeypatch.setattr(application.Inbox, "run", lambda self: self.wake.wait())
    monkeypatch.setattr(application, "create_bot", Mock(return_value=bot))
    monkeypatch.setattr(application, "create_pool", AsyncMock(return_value=pool))
    monkeypatch.setattr(application.Repository, "initialize", AsyncMock())
    monkeypatch.setattr(asyncio.get_running_loop(), "add_signal_handler", Mock())

    async def request(bot, method, **kwargs):
        if isinstance(method, GetMe):
            return User(id=123456789, is_bot=True, first_name="Lab1")
        if isinstance(method, GetWebhookInfo):
            return WebhookInfo(url="", has_custom_certificate=False, pending_update_count=0)
        assert isinstance(method, GetUpdates)
        response = asyncio.get_running_loop().create_future()
        await polls.put(response)
        return await response

    monkeypatch.setattr(bot.session, "make_request", request)
    process = asyncio.create_task(application.run(settings))
    try:
        async with (
            asyncio.timeout(8),
            ClientSession() as session,
        ):

            async def health():
                async with session.get(f"http://127.0.0.1:{unused_tcp_port}/ready") as response:
                    return response.status, (await response.json())["polling"]

            first = await polls.get()
            assert await health() == (503, "unavailable")
            first.set_result([])
            failing = await polls.get()
            assert await health() == (200, "running")
            failing.set_exception(TelegramNetworkError(GetUpdates(), "simulated timeout"))
            recovering = await polls.get()
            assert await health() == (503, "unavailable")
            recovering.set_result([])
            await polls.get()
            assert await health() == (200, "running")
    finally:
        process.cancel()
        await asyncio.gather(process, return_exceptions=True)


async def test_polling_deadline_invalidates_health_and_allows_next_poll(monkeypatch):
    from app import telegram

    polling = PollingMonitor(last_success_at=monotonic())
    monkeypatch.setattr(telegram, "POLL_REQUEST_TIMEOUT", 0.01)

    async def stalled_request(*args):
        await asyncio.Event().wait()

    with pytest.raises(TelegramNetworkError, match="getUpdates request timed out"):
        await polling(stalled_request, Mock(), GetUpdates())
    assert not polling.available
    assert await polling(AsyncMock(return_value=[]), Mock(), GetUpdates()) == []
    assert polling.available


async def test_polling_monitor_only_counts_recent_responses_to_get_updates(monkeypatch):
    from app import telegram

    now = 100.0
    monkeypatch.setattr(telegram, "monotonic", lambda: now)
    polling = PollingMonitor()
    request = AsyncMock(return_value=[])
    await polling(request, Mock(), GetMe())
    assert not polling.available
    await polling(request, Mock(), GetUpdates())
    now += POLL_REQUEST_TIMEOUT + POLL_HEALTH_GRACE
    assert polling.available
    now += 0.001
    assert not polling.available


async def test_telegram_failure_closes_pool_and_session(monkeypatch):
    # Arrange
    from app import __main__ as application

    pool = Mock(close=AsyncMock())
    bot = Mock(
        get_me=AsyncMock(side_effect=ConnectionError("proxy offline")),
        session=Mock(close=AsyncMock()),
    )
    monkeypatch.setattr(application, "create_pool", AsyncMock(return_value=pool))
    monkeypatch.setattr(application, "create_bot", Mock(return_value=bot))
    settings = Settings(bot_token="unused", postgres_password="unused")
    # Act
    with pytest.raises(ConnectionError):
        await application.run(settings)
    # Assert
    pool.close.assert_awaited_once()
    bot.session.close.assert_awaited_once()


async def test_db_failure_closes_http_session(monkeypatch):
    # Arrange
    from app import __main__ as application

    bot = Mock(session=Mock(close=AsyncMock()))
    monkeypatch.setattr(application, "create_pool", AsyncMock(side_effect=ConnectionError))
    monkeypatch.setattr(application, "create_bot", Mock(return_value=bot))
    # Act
    with pytest.raises(ConnectionError):
        await application.run(Settings(bot_token="unused", postgres_password="unused"))
    # Assert
    bot.session.close.assert_awaited_once()


async def test_http_proxy_receives_connect_and_failure_has_no_direct_fallback(unused_tcp_port):
    # Arrange: локальный HTTP CONNECT-прокси отклоняет авторизацию.
    from aiohttp_socks import ProxyError

    from app.telegram import create_bot

    requests = []

    async def proxy(reader, writer):
        try:
            header = await reader.readuntil(b"\r\n\r\n")
            requests.append(header)
            writer.write(b"HTTP/1.1 407 Proxy Authentication Required\r\nContent-Length: 0\r\n\r\n")
            await writer.drain()
        finally:
            writer.close()
            await writer.wait_closed()

    server = await asyncio.start_server(proxy, "127.0.0.1", unused_tcp_port)
    bot = create_bot(
        Settings(
            bot_token="123456789:ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijk",
            postgres_password="unused",
            telegram_proxy_url=f"http://student:password@127.0.0.1:{unused_tcp_port}",
        )
    )
    try:
        # Act / Assert
        with pytest.raises(ProxyError, match="407"):
            async with asyncio.timeout(5):
                await bot.get_me()
        assert requests[0].startswith(b"CONNECT api.telegram.org:443 HTTP/1.1\r\n")
        assert b"Proxy-Authorization: Basic " in requests[0]
    finally:
        await bot.session.close()
        server.close()
        await server.wait_closed()


async def test_poll_does_not_confirm_uncommitted_batch():
    from app.__main__ import poll

    inbox = AsyncMock()
    inbox.ingest.side_effect = [None, ConnectionError("no database")]
    bot = AsyncMock(side_effect=[[Mock(update_id=88)], [Mock(update_id=90)]])
    with pytest.raises(ConnectionError):
        await poll(bot, inbox)
    assert [c.args[0].offset for c in bot.await_args_list] == [None, 89]
    assert inbox.ingest.await_count == 2


async def test_start_retries_transient_error_but_stops_on_config_failure(monkeypatch):
    from app import __main__ as application
    from app.config import ConfigError

    run = AsyncMock(side_effect=[ConnectionError("temporary"), ConfigError("permanent")])
    monkeypatch.setattr(application, "run", run)
    monkeypatch.setattr(asyncio.get_running_loop(), "add_signal_handler", Mock())
    with pytest.raises(ConfigError):
        await application.supervise(Mock())
    assert run.await_count == 2


@pytest.mark.parametrize(
    ("http_code", "remaining", "expected"),
    [(401, None, "unavailable"), (200, 0, "quota"), (200, 4, "ok")],
)
async def test_monitor_uses_only_key_metadata(monkeypatch, http_code, remaining, expected):
    from app import health

    h = HealthState()
    cfg = Settings(bot_token="fake", postgres_password="fake", llm_api_key="not-real")
    http = MagicMock()
    http.get.return_value.__aenter__.return_value = Mock(
        status=http_code,
        json=AsyncMock(
            return_value={"data": {"free_model_daily_requests": {"remaining": remaining}}}
        ),
    )
    monkeypatch.setattr(asyncio, "sleep", AsyncMock(side_effect=asyncio.CancelledError))
    with pytest.raises(asyncio.CancelledError):
        await health.monitor_provider(h, cfg, http)
    assert h.provider.snapshot() == expected and h.remaining == remaining
    assert http.get.call_args.args[0] == "https://openrouter.ai/api/v1/key"
    assert http.get.call_args.kwargs["allow_redirects"] is False
    http.post.assert_not_called()


async def test_diagnostics_staleness_and_delivery(monkeypatch):
    from app import health

    now = 1000
    monkeypatch.setattr(health, "monotonic", lambda: now)
    state = HealthState(
        pool=Mock(
            fetchval=AsyncMock(return_value=True),
            fetchrow=AsyncMock(return_value={"pending": 0, "used": 0, "wait_seconds": 0}),
        ),
        initialized=True,
        worker=asyncio.current_task(),
        polling_task=asyncio.current_task(),
    )
    state.polling.last_success_at = monotonic()
    state.llm.record("ok")
    state.delivery.record("failed")
    assert (await health_result(state))[1]["status"] == "degraded"
    state.delivery.record("ok")
    assert (await health_result(state))[0] == 503
    state.answer.record("ok")
    assert (await health_result(state))[0] == 200
    now += 901
    status, body = await health_result(state)
    assert status == 503 and body["status"] == "unverified" and body["llm"] == "stale"
    assert (await health_result(state, readiness=True))[0] == 200
