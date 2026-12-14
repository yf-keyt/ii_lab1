import asyncio
from time import monotonic
from unittest.mock import AsyncMock, Mock

import pytest
from aiogram.exceptions import TelegramNetworkError
from aiogram.methods import GetMe, GetUpdates, GetWebhookInfo
from aiogram.types import User, WebhookInfo
from aiohttp import ClientSession

from app.config import Settings
from app.health import HealthState, start_health_server
from app.telegram import POLL_HEALTH_GRACE, POLL_REQUEST_TIMEOUT, PollingMonitor, create_bot


async def test_handler_cancellation_completes_before_tracker_close_returns():
    from app.lifecycle import TaskTracker

    tracker = TaskTracker()
    entered = asyncio.Event()
    cleaned_up = asyncio.Event()

    async def handler(event, data):
        entered.set()
        try:
            await asyncio.Event().wait()
        finally:
            cleaned_up.set()

    task = asyncio.create_task(tracker(handler, None, {}))
    await entered.wait()
    await tracker.close()
    assert task.cancelled()
    assert cleaned_up.is_set()
    assert not tracker.tasks
    assert await tracker(AsyncMock(side_effect=AssertionError), None, {}) is None


async def test_http_health_returns_503_then_200(unused_tcp_port):
    # Arrange
    pool = Mock(fetchval=AsyncMock(return_value=1))
    state = HealthState(pool=pool)
    runner = await start_health_server(state, unused_tcp_port)
    task = asyncio.create_task(asyncio.Event().wait())
    try:
        async with ClientSession() as session:
            # Act / Assert
            async with session.get(f"http://127.0.0.1:{unused_tcp_port}/health") as response:
                assert response.status == 503
            state.initialized, state.polling_task = True, task
            state.polling.last_success_at = monotonic()
            async with session.get(f"http://127.0.0.1:{unused_tcp_port}/health") as response:
                assert response.status == 200
                assert await response.json() == {
                    "status": "ok",
                    "database": "ok",
                    "polling": "running",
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
    pool = Mock(close=AsyncMock(), fetchval=AsyncMock(return_value=1))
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
                async with session.get(f"http://127.0.0.1:{unused_tcp_port}/health") as response:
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
