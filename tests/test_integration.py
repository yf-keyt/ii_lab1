"""RUN_INTEGRATION=1 python -m pytest -m integration -v.

Тест создаёт собственные контейнер и volume; пользовательскую БД не использует.
"""

import asyncio
import json
import os
import secrets
import socket
import time
from dataclasses import replace

import asyncpg
import pytest
from test_lab1 import harness as shared_harness

from app.config import Settings
from app.db import create_pool
from app.health import HealthState, health_result
from scripts.common import CommandError, run_command

harness = shared_harness

pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(
        os.environ.get("RUN_INTEGRATION") != "1",
        reason="Включите RUN_INTEGRATION=1 для Docker-тестов",
    ),
]


@pytest.fixture
def database():
    name = "itmo-test-" + secrets.token_hex(6)
    volume = name + "-data"
    password = secrets.token_urlsafe(24)

    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]

    def docker(*args):
        return run_command(["docker", *args], label="Интеграционный Docker-тест", timeout=180)

    def wait_until_ready():
        deadline = time.monotonic() + 60
        while True:
            try:
                docker("exec", name, "pg_isready", "-h", "127.0.0.1", "-U", "bot", "-d", "bot")
                return
            except CommandError:
                if time.monotonic() >= deadline:
                    raise
                time.sleep(1)

    docker("info")
    docker("volume", "create", volume)
    try:
        docker(
            "run",
            "-d",
            "--name",
            name,
            "-p",
            f"127.0.0.1:{port}:5432",
            "-e",
            "POSTGRES_DB=bot",
            "-e",
            "POSTGRES_USER=bot",
            "-e",
            f"POSTGRES_PASSWORD={password}",
            "--mount",
            f"type=volume,source={volume},target=/var/lib/postgresql/data",
            "postgres:16-bookworm",
        )
        info = json.loads(docker("inspect", name))[0]
        assert int(info["NetworkSettings"]["Ports"]["5432/tcp"][0]["HostPort"]) == port
        wait_until_ready()
        yield (
            Settings(
                bot_token="123456789:ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijk",
                postgres_password=password,
                postgres_port=port,
            ),
            docker,
            wait_until_ready,
            name,
        )
    finally:
        try:
            docker("rm", "-f", name)
        finally:
            docker("volume", "rm", volume)


async def test_real_db_password_restart_health_and_persistence(database):
    # Arrange
    settings, docker, wait_until_ready, name = database
    pool = await create_pool(settings)
    task = asyncio.create_task(asyncio.Event().wait())
    state = HealthState(pool=pool, initialized=True, polling_task=task, worker=task)
    state.polling.last_success_at = time.monotonic()
    try:
        from app.storage import Repository

        await Repository(pool, settings).initialize()
        await pool.execute("CREATE TABLE integration_probe (value text NOT NULL)")
        await pool.execute("INSERT INTO integration_probe VALUES ($1)", "Сохранилось 👋")
        # Act / Assert: реальное подключение и ошибка пароля.
        assert (await health_result(state, readiness=True))[0] == 200
        with pytest.raises(asyncpg.InvalidPasswordError):
            await create_pool(replace(settings, postgres_password="wrong-password"))
        # Act / Assert: потеря соединения и сохранность данных после запуска.
        await asyncio.to_thread(docker, "stop", name)
        assert (await health_result(state, readiness=True))[0] == 503
        await asyncio.to_thread(docker, "start", name)
        await asyncio.to_thread(wait_until_ready)
        for _ in range(60):
            state.polling.last_success_at = time.monotonic()
            if (await health_result(state, readiness=True))[0] == 200:
                break
            await asyncio.sleep(1)
        assert (await health_result(state, readiness=True))[0] == 200
        assert await pool.fetchval("SELECT value FROM integration_probe") == "Сохранилось 👋"
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        await pool.close()


async def test_lab1_storage_persistence_isolation_locks_and_retention(database):
    from app.context import Turn
    from app.storage import BusyError, Preferences, Repository

    settings, _, _, _ = database
    pool = await create_pool(settings)
    repository = Repository(pool, settings)
    try:
        await pool.execute(
            "CREATE TABLE lab_schema_version (version integer PRIMARY KEY); "
            "INSERT INTO lab_schema_version VALUES (1); "
            "CREATE TABLE assistant_users (user_id bigint PRIMARY KEY, "
            "mode text NOT NULL DEFAULT 'study', temperature numeric(2,1) NOT NULL DEFAULT 0.3); "
            "INSERT INTO assistant_users VALUES (99, 'translate', 0.7)"
        )
        await repository.initialize()
        await repository.initialize()
        async with repository.session(99) as legacy:
            assert await legacy.preferences() == Preferences("translate", 0.7)
            await legacy.save_turn("Добрый день", "Guten Tag", language="немецкий")
        async with repository.session(41) as user:
            await user.save_turn("Вопрос", "Ответ")
            await user.set_temperature(0.7)
            with pytest.raises(BusyError):
                async with repository.session(41):
                    pytest.fail("Concurrent user session must be rejected")
            async with repository.session(42) as other:
                assert await other.history() == []
                await other.save_turn("Другой", "Другой ответ")
        # Recreate the pool to prove state is stored in PostgreSQL, not process memory.
        await pool.close()
        pool = await create_pool(settings)
        repository = Repository(pool, settings)
        await repository.initialize()
        async with repository.session(99) as legacy:
            assert await legacy.preferences() == Preferences("translate", 0.7, "немецкий")
        async with repository.session(41) as user:
            assert await user.preferences() == Preferences("study", 0.7)
            assert await user.history() == [Turn("Вопрос", "Ответ")]
            await user.set_mode("review")
            assert await user.history() == []
            assert await user.preferences() == Preferences("review", 0.7)
            await user.set_mode("translate")
            await user.save_turn("Текст", "Text", language="английский")
            assert (await user.preferences()).translation_language == "английский"
            await user.set_mode("review")
            await user.save_turn("Код", "Проверка")
            await user.reset()
            assert await user.preferences() == Preferences("review", 0.7)
        async with repository.session(42) as other:
            assert await other.history() == [Turn("Другой", "Другой ответ")]
            assert await other.preferences() == Preferences("study", 0.3)
        bounded = Repository(pool, replace(settings, history_max_messages=2))
        async with bounded.session(41) as user:
            await user.save_turn("Первый", "1")
            await user.save_turn("Второй", "2")
            assert await user.history() == [Turn("Второй", "2")]
        with pytest.raises(RuntimeError):
            async with repository.session(41):
                raise RuntimeError("Simulated failure")
        async with repository.session(41) as user:
            assert await user.history() == [Turn("Второй", "2")]
    finally:
        await pool.close()


@pytest.mark.skipif(os.getenv("RUN_LOAD") != "1", reason="Explicit RUN_LOAD=1 required")
async def test_all_handlers_can_wait_for_answers_without_blocking_health(database, harness):
    from app.llm import Completion
    from app.storage import Repository

    settings, *_ = database
    send, bridge, client, _ = harness
    total = settings.max_concurrent_updates
    assert total == 32
    waiting = asyncio.Event()
    release = asyncio.Event()

    async def delayed_answer(messages, temperature):
        if client.complete.await_count == total:
            waiting.set()
        await release.wait()
        return Completion("Ответ", {}, "stop")

    client.complete.side_effect = delayed_answer
    async with await create_pool(settings) as pool:
        repository = Repository(pool, settings)
        await repository.initialize()
        bridge.session = repository.session
        async with asyncio.TaskGroup() as group:
            for user_id in range(1, total + 1):
                group.create_task(send(f"Вопрос {user_id}", user_id))
            try:
                async with asyncio.timeout(12):
                    await waiting.wait()
                assert await send("Повтор", 1) == [
                    "Предыдущий запрос ещё обрабатывается. Повторите позже."
                ]
                state = HealthState(
                    pool=pool,
                    initialized=True,
                    polling_task=asyncio.current_task(),
                    worker=asyncio.current_task(),
                )
                state.polling.last_success_at = time.monotonic()
                async with asyncio.timeout(3):
                    assert (await health_result(state, readiness=True))[0] == 200
            finally:
                release.set()
        assert client.complete.await_count == total
        assert await pool.fetchval("SELECT count(DISTINCT user_id) FROM assistant_turns") == total


async def test_translation_language_change_commits_with_reply_or_rolls_back(database):
    from app.context import Turn
    from app.storage import Repository

    settings, *_ = database
    async with await create_pool(settings) as pool:
        repository = Repository(pool, settings)
        await repository.initialize()
        async with repository.session(43) as user:
            await user.set_mode("translate")
            await user.save_turn("Один", "One", language="английский")
            await user.save_turn("Два", "Two", language="английский")
            with pytest.raises(asyncpg.NotNullViolationError):
                await user.save_turn("Три", None, language="немецкий")
            assert (await user.preferences()).translation_language == "английский"
            assert await user.history() == [Turn("Один", "One"), Turn("Два", "Two")]
            await user.save_turn("Три", "Drei", language="немецкий")
        async with repository.session(43) as user:
            assert (await user.preferences()).translation_language == "немецкий"
            assert await user.history() == [Turn("Три", "Drei")]
