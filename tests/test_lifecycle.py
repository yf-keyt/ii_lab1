import asyncio
from unittest.mock import AsyncMock, Mock

import pytest
from aiohttp import ClientSession

from app.config import Settings
from app.health import HealthState, start_health_server


@pytest.mark.parametrize("expires", [True, False])
async def test_drain_commits_or_cancels_before_close(expires):
    from app.lifecycle import drain

    stop, started, cleaned = asyncio.Event(), asyncio.Event(), asyncio.Event()
    inbox = Mock(stop=stop.set)

    async def work():
        started.set()
        try:
            await stop.wait()
            if expires:
                await asyncio.Event().wait()
        finally:
            cleaned.set()

    task = asyncio.create_task(work())
    await started.wait()
    await drain(inbox, task, 0.02 if expires else 1)
    assert task.done() and task.cancelled() is expires
    assert stop.is_set() and cleaned.is_set()


async def test_http_health_returns_503_then_200(unused_tcp_port):
    # Arrange
    pool = Mock(fetchval=AsyncMock(return_value=True))
    state = HealthState(pool=pool)
    runner = await start_health_server(state, unused_tcp_port)
    task = asyncio.create_task(asyncio.Event().wait())
    try:
        async with ClientSession() as session:
            # Act / Assert
            async with session.get(f"http://127.0.0.1:{unused_tcp_port}/health") as response:
                assert response.status == 503
            from time import monotonic

            state.initialized, state.polling_task, state.worker = True, task, task
            state.notifications = task
            state.polling.last_success_at = monotonic()
            url = f"http://127.0.0.1:{unused_tcp_port}"
            async with session.get(url + "/ready") as response:
                assert response.status == 200
                assert (await response.json())["workers"] == "running"
            async with session.get(url + "/health") as response:
                assert response.status == 503
                assert (await response.json())["status"] == "unverified"
            for observation in (state.llm, state.answer, state.delivery, state.mcp):
                observation.record("ok")
            async with session.get(url + "/health") as response:
                assert response.status == 200
                assert (await response.json())["status"] == "ok"
            state.llm.record("quota")
            async with session.get(url + "/health") as response:
                assert response.status == 503
                assert (await response.json())["llm"] == "quota"
            async with session.get(url + "/ready") as response:
                assert response.status == 200
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        await runner.cleanup()


async def test_telegram_failure_closes_pool_and_session(monkeypatch):
    # Arrange
    from app import __main__ as application

    pool = Mock(close=AsyncMock())
    bot = Mock(
        id=1,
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


async def test_no_offset_ack_on_failed_persistence():
    from aiogram.exceptions import TelegramUnauthorizedError
    from aiogram.methods import GetUpdates

    from app.jobs import poll

    batch = [Mock(update_id=40), Mock(update_id=42)]
    stop = TelegramUnauthorizedError(GetUpdates(), "stop")
    for fails in (True, False):
        bot = AsyncMock(side_effect=[batch, stop])
        inbox = AsyncMock()
        if fails:
            inbox.ingest.side_effect = ConnectionError()
        with pytest.raises(ConnectionError if fails else TelegramUnauthorizedError):
            await poll(bot, inbox)
        inbox.ingest.assert_awaited_once_with(batch)
        assert [c.args[0].offset for c in bot.await_args_list] == ([None] if fails else [None, 43])


async def test_stale_polling_timeout_and_recovery(monkeypatch):
    from aiogram.exceptions import TelegramNetworkError
    from aiogram.methods import GetUpdates, SendMessage

    from app import telegram

    monitor = telegram.PollingMonitor()
    request = AsyncMock(return_value=[])
    assert not monitor.available
    await monitor(request, None, GetUpdates())
    assert monitor.available
    monitor.last_success_at -= 26
    await monitor(request, None, SendMessage(chat_id=41, text="message"))
    assert not monitor.available
    monkeypatch.setattr(telegram, "POLL_REQUEST_TIMEOUT", 0)

    async def hang(*args):
        await asyncio.Event().wait()

    with pytest.raises(TelegramNetworkError):
        await monitor(hang, None, GetUpdates())
    assert monitor.last_success_at is None
    await monitor(request, None, GetUpdates())
    assert monitor.available
    with pytest.raises(ConnectionError):
        await monitor(AsyncMock(side_effect=ConnectionError), None, GetUpdates())
    assert not monitor.available


async def test_health_expiry_worker_loss_and_recovery():
    from time import monotonic

    from app.health import health_result

    h = HealthState(
        pool=Mock(fetchval=AsyncMock(return_value=True)),
        initialized=True,
        worker=asyncio.current_task(),
        notifications=asyncio.current_task(),
        polling_task=asyncio.current_task(),
    )
    h.polling.last_success_at = monotonic()
    for item in (h.answer, h.llm, h.mcp, h.delivery):
        item.record("ok")
    h.llm.at -= 901
    status, body = await health_result(h)
    assert (status, body["status"], body["llm"]) == (503, "unverified", "stale")
    h.llm.record("ok")
    assert (await health_result(h))[0] == 200
    h.worker = None
    assert (await health_result(h, readiness=True))[0] == 503


@pytest.mark.parametrize("ready,code", [(True, 200), (False, 200), (False, 503)])
def test_diagnostics_cli_selects_probe_and_filters_unknown_fields(monkeypatch, ready, code, capsys):
    from io import BytesIO
    from urllib.error import HTTPError

    from app import healthcheck

    monkeypatch.setattr("sys.argv", ["healthcheck"] + (["--ready"] if ready else []))
    monkeypatch.setattr(healthcheck.Settings, "load", Mock(return_value=Mock(health_port=8888)))
    client = Mock()
    monkeypatch.setattr(healthcheck, "build_opener", Mock(return_value=client))
    if code == 503:
        body = BytesIO(b'{"status":"unverified","raw":"secret"}')
        client.open.side_effect = HTTPError("local", 503, "error", {}, body)
    else:
        client.open.return_value = BytesIO(b'{"status":"ok","raw":"secret"}')
    assert healthcheck.main() == int(code != 200)
    url = "http://127.0.0.1:8888/" + ("ready" if ready else "health")
    client.open.assert_called_once_with(url, timeout=5)
    result = capsys.readouterr().out
    assert "secret" not in result
    assert ("подтверждены" in result) == (not ready and code == 200)


async def test_malformed_poll_retries_same_offset_without_logging_payload(monkeypatch, caplog):
    from aiogram.exceptions import ClientDecodeError, TelegramUnauthorizedError
    from aiogram.methods import GetUpdates

    from app import jobs

    pause = AsyncMock()
    monkeypatch.setattr(jobs.asyncio, "sleep", pause)
    first, second = [Mock(update_id=10)], [Mock(update_id=11)]
    bot = AsyncMock(
        side_effect=[
            first,
            ClientDecodeError("bad", ValueError(), "PRIVATE_CONTENT"),
            second,
            TelegramUnauthorizedError(GetUpdates(), "stop"),
        ]
    )
    inbox = AsyncMock()
    with pytest.raises(TelegramUnauthorizedError):
        await jobs.poll(bot, inbox)
    assert [c.args[0].offset for c in bot.await_args_list] == [None, 11, 11, 12]
    assert [c.args[0] for c in inbox.ingest.await_args_list] == [first, second]
    pause.assert_awaited_once_with(1)
    assert "PRIVATE_CONTENT" not in caplog.text


async def test_notification_worker_loss_invalidates_readiness():
    from time import monotonic

    from app.health import health_result

    task = asyncio.current_task()
    state = HealthState(
        pool=Mock(fetchval=AsyncMock(return_value=True)),
        initialized=True,
        worker=task,
        polling_task=task,
    )
    state.polling.last_success_at = monotonic()
    status, body = await health_result(state, readiness=True)
    assert status == 503 and body["notifications"] == "stopped"
    state.notifications = task
    assert (await health_result(state, readiness=True))[0] == 200


async def test_shutdown_during_dequeue_cannot_start_new_delivery():
    from app.jobs import Inbox

    repo = Mock()
    repo.settings.max_concurrent_updates = 2
    repo.pool.execute = AsyncMock()
    inbox = Inbox(repo, Mock(id=42), Mock(), HealthState())

    async def fetched(*args):
        inbox.stop()
        return [{"owner_id": 41}]

    repo.pool.fetch = AsyncMock(side_effect=fetched)
    inbox.process = AsyncMock()
    await inbox.run()
    inbox.process.assert_not_awaited()


async def test_transient_failure_restarts_service_but_invalid_config_stops(monkeypatch, caplog):
    from app import __main__ as application
    from app.config import ConfigError

    monkeypatch.setattr(asyncio.get_running_loop(), "add_signal_handler", Mock())
    attempts = AsyncMock(side_effect=[ConnectionError("private"), ConfigError("configuration")])
    monkeypatch.setattr(application, "run", attempts)
    with pytest.raises(ConfigError):
        await application.supervise(Mock())
    assert attempts.await_count == 2
    assert "private" not in caplog.text
