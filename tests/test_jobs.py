"""End-to-end inbox tests with disposable PostgreSQL and simulated transport."""

import asyncio
import os
import time
from dataclasses import replace
from datetime import UTC, datetime
from unittest.mock import AsyncMock

import asyncpg
import pytest
from aiogram import Bot, Dispatcher
from aiogram.exceptions import TelegramNetworkError, TelegramRetryAfter
from aiogram.methods import SendMessage
from aiogram.types import Chat, Message, Update, User
from test_integration import database as shared_db
from test_lab1 import TOKEN, translation_answer

from app.context import Turn
from app.db import create_pool
from app.dialogue import Dialogue
from app.handlers.assistant import create_router
from app.health import HealthState, health_result
from app.jobs import Inbox, Reply, Work
from app.llm import Completion, LLMError
from app.storage import Repository

database = shared_db
pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(os.getenv("RUN_INTEGRATION") != "1", reason="Docker only"),
]


def incoming(i, text, owner=41, kind="private"):
    return Update(
        update_id=i,
        message=Message(
            message_id=i,
            date=datetime.now(UTC),
            chat=Chat(id=owner, type=kind),
            from_user=User(id=owner, is_bot=False, first_name="Demo"),
            text=text,
        ),
    )


class System:
    def __init__(self, repo):
        self.repo = repo
        self.pool = repo.pool
        self.state = HealthState(pool=repo.pool)
        self.bot = Bot(TOKEN)
        self.bot.session = AsyncMock(side_effect=self.transport)
        self.received = []
        self.fail = None
        self.model = AsyncMock()
        self.model.complete.return_value = Completion("Ответ", {}, "stop")
        dp = Dispatcher()
        dp.include_router(create_router(repo, Dialogue(self.model, repo.settings), self.state))
        self.inbox = Inbox(repo, self.bot, dp)

    async def transport(self, bot, method, **kwargs):
        if isinstance(method, SendMessage):
            if self.fail:
                self.fail(method)
            self.received.append(method.text)
        return True

    async def send(self, i, text, owner=41):
        await self.inbox.ingest([incoming(i, text, owner)])
        await self.inbox.process(owner)


@pytest.fixture
async def system(database):
    cfg, *_ = database
    async with await create_pool(cfg) as pool:
        repo = Repository(pool, cfg)
        await repo.initialize()
        yield System(repo)


async def test_queued_reset_and_duplicate_while_busy(system):
    s = system
    start, release, last = asyncio.Event(), asyncio.Event(), asyncio.Event()

    async def slow(messages, temp, **kwargs):
        if messages[-1]["content"] == "Добрый день":
            last.set()
        start.set()
        await release.wait()
        if kwargs:
            return translation_answer("Hello")
        return Completion("Ответ", {}, "stop")

    s.model.complete.side_effect = slow
    await s.inbox.ingest(
        [incoming(1, "/translate привет на английский"), incoming(2, "ignored", kind="group")]
    )
    runner = asyncio.create_task(s.inbox.run())
    try:
        async with asyncio.timeout(8):
            await start.wait()
            await s.inbox.ingest(
                [
                    incoming(1, "дубль"),
                    incoming(3, "/settings 0.7"),
                    incoming(4, "/reset"),
                    incoming(5, "Добрый день"),
                ]
            )
            assert await s.pool.fetchval("SELECT count(*) FROM lab1_inbox") == 4
            release.set()
            await last.wait()
    finally:
        release.set()
        s.inbox.stop()
        await runner
    assert s.model.complete.await_count == 2
    messages, temp = s.model.complete.call_args.args
    assert len(messages) == 2 and temp == 0.7
    assert any("сброшены" in m for m in s.received)
    await s.send(5, "Добрый день")
    assert s.model.complete.await_count == 2
    assert await s.pool.fetchval("SELECT count(*) FROM assistant_turns") == 1
    assert (
        await s.pool.fetchval(
            "SELECT count(*) FROM lab1_inbox WHERE body IS NOT NULL OR payload IS NOT NULL"
        )
        == 0
    )


async def test_delivery_fails_then_retry_without_second_generation(system):
    s = system
    s.model.complete.return_value = Completion("a" * 4096 + "конец", {}, "stop")

    def unavailable(method):
        if method.text == "конец":
            raise TelegramNetworkError(method, "down")

    s.fail = unavailable
    await s.send(1, "Вопрос")
    assert s.received == ["a" * 4096]
    assert s.state.delivery.status == "failed"
    assert await s.pool.fetchval("SELECT count(*) FROM assistant_turns") == 0
    s.fail = None
    await s.send(2, "/retry", 42)
    assert s.state.answer.status == "failed"
    assert s.received[-1].startswith("Нет сохранённого")
    await s.send(3, "/retry")
    assert s.received[-1] == "конец"
    assert s.received.count("a" * 4096) == 1
    assert s.state.delivery.status == "ok"
    assert s.state.answer.status == "ok"
    assert (
        await s.pool.fetchval("SELECT assistant_text FROM assistant_turns") == "a" * 4096 + "конец"
    )
    await s.send(4, "/retry")
    assert s.received[-1].startswith("Нет сохранённого")
    s.model.complete.assert_awaited_once()
    s.fail = unavailable
    await s.send(5, "Повтор")
    s.fail = None
    await s.send(6, "/reset")
    await s.send(7, "/retry")
    assert s.received[-1].startswith("Нет сохранённого")
    assert await s.pool.fetchval("SELECT count(*) FROM assistant_turns") == 0


async def test_resume_after_recreating_pool_and_retry_after(system):
    s = system
    await s.inbox.ingest(
        [incoming(11, "в процессе"), incoming(12, "ожидает отправки"), incoming(13, "новый")]
    )
    async with s.repo.session(41) as user:
        rows = await s.pool.fetch("SELECT * FROM lab1_inbox ORDER BY seq")
        await Work(user, rows[0]).reserve()
        job = Work(user, rows[1])
        await job.reserve()
        await job.cache(Reply("готово", "ожидает отправки"))
    async with await create_pool(s.repo.settings) as pool:
        new = System(Repository(pool, s.repo.settings))
        await new.repo.initialize()
        await new.inbox.process(41)
        assert "прервалась" in new.received[0]

        def busy(method):
            raise TelegramRetryAfter(method, "retry", 1)

        new.fail = busy
        await new.inbox.process(41)
        assert await pool.fetchval("SELECT attempts FROM lab1_inbox WHERE update_id=12") == 1
        new.fail = None
        await pool.execute("UPDATE lab1_inbox SET due=now()")
        await new.inbox.process(41)
        assert new.received[-1] == "готово"
        new.model.complete.assert_not_awaited()
        await new.inbox.process(41)
        assert new.model.complete.await_count == 1
        assert new.model.complete.call_args.args[0][-2]["content"] == "готово"
        await new.inbox.ingest([incoming(14, "неясная доставка")])
        row = await pool.fetchrow("SELECT * FROM lab1_inbox WHERE update_id=14")
        async with new.repo.session(41) as session:
            work = Work(session, row)
            await work.cache(Reply("доставить", "неясная доставка"))
            await work.sending()
        await new.inbox.process(41)
        assert await pool.fetchval("SELECT state FROM lab1_inbox WHERE update_id=14") == "failed"
        await new.send(15, "/retry")
        assert new.received[-1] == "доставить"
        new.model.complete.assert_awaited_once()


async def test_atomic_quota_and_cooldown(system):
    s = system
    cfg = s.repo.settings
    s.repo.settings = replace(cfg, minute_limit=1)
    await s.inbox.ingest([incoming(1, "текст", 41), incoming(2, "текст", 42)])
    await asyncio.gather(s.inbox.process(41), s.inbox.process(42))
    assert s.model.complete.await_count == 1
    assert any("минуту" in msg for msg in s.received)
    owner = await s.pool.fetchval("SELECT owner FROM lab1_calls")
    await s.send(3, "/reset", owner)
    await s.send(4, "/settings", owner)
    assert s.received[-1].startswith("Режим")
    s.repo.settings = replace(cfg, user_minute_limit=1)
    await s.send(5, "ещё", owner)
    assert "минуту" in s.received[-1]
    s.repo.settings = replace(cfg, user_daily_limit=1)
    await s.send(6, "ещё", owner)
    assert "Ваш суточный" in s.received[-1]
    s.repo.settings = replace(cfg, daily_limit=1)
    await s.send(7, "ещё", 53)
    assert "Общий суточный" in s.received[-1]
    await s.pool.execute("UPDATE lab1_calls SET at_time=now()-interval '25 hours'")
    s.model.complete.side_effect = LLMError("quota", 10)
    await s.send(8, "ещё", 53)
    assert "10 с." in s.received[-1]
    await s.send(9, "ещё", 54)
    assert "частоту" in s.received[-1]
    assert s.model.complete.await_count == 2
    assert await s.pool.fetchval("SELECT count(*) FROM lab1_calls") == 2


async def test_history_schema_and_health(system):
    s = system
    async with s.repo.session(41) as user:
        await user.save_turn("проект", "Кедр")
        await user.save_turn("вопрос", "я" * 2500)
        assert len(await user.history()) == 2
        await user.set_mode("study")
        assert len(await user.history()) == 2
        await user.set_mode("translate")
        await user.save_turn("текст", "Куда?")
        await user.save_turn("на немецкий", "Text", language="немецкий")
        assert (await user.history())[0] == Turn("текст", "Куда?")
        await user.reset()
        assert not await user.history()
        assert (await user.preferences()).translation_language is None
    h = s.state
    h.worker = h.polling_task = asyncio.current_task()
    h.polling.last_success_at = time.monotonic()
    h.initialized = True
    assert (await health_result(h))[1]["status"] == "unverified"
    await s.send(20, "неверный JSON")
    code, body = await health_result(h)
    assert code == 503 and body["llm"] == "invalid" and body["status"] == "degraded"
    assert (await health_result(h, readiness=True))[0] == 200
    s.model.complete.return_value = translation_answer("success")
    await s.send(21, "успех")
    code, body = await health_result(h)
    assert code == 200 and body["local_daily_remaining"] == 48 and body["pending"] == 0, body
    await s.pool.execute("ALTER TABLE assistant_users RENAME COLUMN temperature TO old_temp")
    with pytest.raises(asyncpg.UndefinedColumnError):
        await s.repo.initialize()
    assert (await health_result(h, readiness=True))[0] == 503


async def test_failed_reply_expires_and_old_dedup_records_are_pruned(system):
    s = system

    def offline(method):
        raise TelegramNetworkError(method, "down")

    s.fail = offline
    await s.send(1, "Старт")
    await s.pool.execute("UPDATE lab1_inbox SET created=now()-interval '25 hours'")
    s.fail = None
    await s.send(2, "/retry")
    assert s.received[-1].startswith("Нет сохранённого")
    s.model.complete.assert_awaited_once()
    await s.pool.execute("UPDATE lab1_inbox SET created=now()-interval '3 days'")
    cleaned = asyncio.Event()
    s.fail = lambda method: cleaned.set()
    await s.inbox.ingest([incoming(3, "/settings")])
    runner = asyncio.create_task(s.inbox.run())
    try:
        # The first pickup happens after housekeeping has committed.
        async with asyncio.timeout(4):
            await cleaned.wait()
    finally:
        s.inbox.stop()
        await runner
    # A recent quota reservation must survive even if the request itself is old.
    assert await s.pool.fetchval("SELECT count(*) FROM lab1_inbox WHERE update_id=2") == 0
    row = await s.pool.fetchrow("SELECT * FROM lab1_inbox WHERE update_id=1")
    assert row["update_id"] == 1 and row["payload"] is None and row["state"] == "done"
    assert await s.pool.fetchval("SELECT count(*) FROM lab1_calls") == 1
