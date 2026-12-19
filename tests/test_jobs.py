import asyncio
import os
from time import monotonic

import pytest
from aiogram.exceptions import TelegramRetryAfter
from aiogram.methods import SendMessage
from aiogram.types import CallbackQuery, Chat, Message, Update, User
from test_agent import text_reply
from test_clarification_integration import live as live
from test_integration import database as database

from app.health import HealthState, health_result
from app.jobs import Inbox
from app.llm import LLMError

pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(os.environ.get("RUN_INTEGRATION") != "1", reason="PostgreSQL Docker"),
]


def event(i, text, owner=41, *, callback=False):
    user = User(id=owner, is_bot=False, first_name="Demo")
    msg = Message(
        message_id=i, date=1, chat=Chat(id=owner, type="private"), from_user=user, text=text
    )
    if callback:
        return Update(
            update_id=i,
            callback_query=CallbackQuery(
                id=str(i), from_user=user, chat_instance="one", data=text, message=msg
            ),
        )
    return Update(update_id=i, message=msg)


def inbox(s):
    task = asyncio.current_task()
    health = HealthState(pool=s.pool, initialized=True, worker=task, polling_task=task)
    health.polling.last_success_at = monotonic()
    return Inbox(s.repo, s.bot, s.dispatcher, health)


def sent(s):
    return [c.args[1] for c in s.bot.session.await_args_list if isinstance(c.args[1], SendMessage)]


async def test_crash_in_send_is_not_replayed_until_owner_retry(live):
    s, q = live, inbox(live)
    s.llm.return_value = text_reply("respond", "Полный ответ")
    entered = asyncio.Event()
    normal = s.bot.session.side_effect

    async def hang(bot, method, **kw):
        if isinstance(method, SendMessage):
            entered.set()
            await asyncio.Event().wait()
        return True

    s.bot.session.side_effect = hang
    await q.ingest([event(1, "вопрос")])
    task = asyncio.create_task(q.process(41))
    await asyncio.wait_for(entered.wait(), 5)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert await s.pool.fetchval("SELECT state FROM delivery_jobs") == "sending"
    s.bot.session.side_effect = normal
    restarted = inbox(s)
    await restarted.ingest([event(1, "вопрос"), event(2, "/retry", 42), event(3, "/why")])
    await restarted.process(41)
    assert len(sent(s)) == 1
    assert not await s.pool.fetchval("SELECT count(*) FROM assistant_turns")
    await restarted.process(42)
    assert "Нет сохранённого" in sent(s)[-1].text
    await restarted.process(41)
    assert "не подтверждена" in sent(s)[-1].text
    await restarted.ingest([event(4, "/retry"), event(5, "/why")])
    await restarted.process(41)
    assert sent(s)[-1].text == "Полный ответ"
    await restarted.process(41)
    assert "доставлено" in sent(s)[-1].text
    assert s.llm.await_count == 1
    assert await s.pool.fetchval("SELECT count(*) FROM assistant_turns") == 1
    assert not await s.pool.fetchval(
        "SELECT count(*) FROM delivery_jobs WHERE payload IS NOT NULL OR body IS NOT NULL"
    )


async def test_rate_limit_order_recovery_and_exhaustion(live):
    s, q = live, inbox(live)
    s.llm.return_value = text_reply("respond", "Ответ")

    async def limited(bot, method, **kw):
        if isinstance(method, SendMessage):
            raise TelegramRetryAfter(method, "slow", retry_after=30)
        return True

    normal = s.bot.session.side_effect
    s.bot.session.side_effect = limited
    await q.ingest([event(1, "Что такое граф?"), event(2, "/settings")])
    await q.process(41)
    await q.process(41)
    assert len(sent(s)) == 1
    assert await s.pool.fetchval("SELECT state FROM delivery_jobs WHERE update_id=2") == "queued"
    for _ in range(2):
        await s.pool.execute("UPDATE delivery_jobs SET due=now()")
        await inbox(s).process(41)
    assert len(sent(s)) == 3 and s.llm.await_count == 1
    assert await s.pool.fetchval("SELECT state FROM delivery_jobs WHERE update_id=1") == "failed"
    s.bot.session.side_effect = normal
    await q.process(41)
    assert "/study" in sent(s)[-1].text
    await s.pool.execute("UPDATE delivery_jobs SET created=now()-interval '25 hours'")
    await q.ingest([event(3, "/retry")])
    await q.process(41)
    assert "Нет сохранённого" in sent(s)[-1].text


async def test_batch_race_restart_fifo_reset_and_second_owner(live):
    s, q = live, inbox(live)
    entered, finish = asyncio.Event(), asyncio.Event()

    async def delayed(*args):
        entered.set()
        await finish.wait()
        return text_reply("respond", "Ответ")

    s.llm.side_effect = delayed
    batch = [event(1, "вопрос"), event(2, "/reset")]
    await asyncio.gather(q.ingest(batch), q.ingest(batch))
    assert await s.pool.fetchval("SELECT count(*) FROM delivery_jobs") == 2
    q = inbox(s)
    other, reset = asyncio.Event(), asyncio.Event()

    async def transport(bot, method, **kw):
        if isinstance(method, SendMessage):
            if method.chat_id == 42:
                other.set()
            elif "сброшены" in method.text:
                reset.set()
        return True

    s.bot.session.side_effect = transport
    worker = asyncio.create_task(q.run())
    try:
        async with asyncio.timeout(10):
            await entered.wait()
            await q.ingest([event(1, "вопрос"), event(3, "/settings", 42)])
            await other.wait()
            assert [m.chat_id for m in sent(s)] == [42]
            finish.set()
            await reset.wait()
    finally:
        finish.set()
        q.stop()
        await worker
    assert len(sent(s)) == 3 and "сброшены" in sent(s)[-1].text
    assert not await s.pool.fetchval("SELECT count(*) FROM delivery_jobs WHERE state <> 'done'")
    assert s.llm.await_count == 1
    assert not await s.pool.fetchval("SELECT count(*) FROM assistant_turns")


async def test_private_buttons_restart_duplicate_confirmation_and_reset(live):
    s, q = live, inbox(live)
    offer = event(2, "/remind 2090-10-10T12:00 | текст")
    await q.ingest([event(1, "/timezone UTC"), offer, offer])
    await q.process(41)
    await q.process(41)
    assert len(sent(s)) == 2
    data = sent(s)[-1].reply_markup.inline_keyboard[0][0].callback_data
    click = event(3, data, callback=True)
    await q.ingest([click, click, event(4, "/reset")])
    await inbox(s).process(41)
    assert "сохранено" in sent(s)[-1].text
    await q.process(41)
    assert len(sent(s)) == 4
    assert await s.pool.fetchval("SELECT count(*) FROM reminders") == 1
    assert await s.pool.fetchval("SELECT count(*) FROM agent_decisions WHERE delivery='sent'") == 2


async def test_quota_keeps_commands_ready_but_no_false_health(live):
    s, q = live, inbox(live)
    for check in (q.health.llm, q.health.mcp, q.health.answer, q.health.delivery):
        check.record("ok")
    assert (await health_result(q.health))[0] == 200
    s.llm.side_effect = LLMError("quota")
    await q.ingest([event(1, "Объясни множества"), event(2, "/tools")])
    await q.process(41)
    await q.process(41)
    assert "get_schedule" in sent(s)[-1].text
    status, body = await health_result(q.health)
    assert status == 503 and body["status"] == "degraded" and body["llm"] == "quota"
    assert (await health_result(q.health, readiness=True))[0] == 200
    assert s.llm.await_count == 1
