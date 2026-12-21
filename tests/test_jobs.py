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
from test_llm import endpoint as endpoint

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


@pytest.mark.parametrize("kind", ["reminder", "clarification", "weather"])
async def test_retry_expired_action_never_reissues_stale_question_or_button(live, kind):
    from aiogram.exceptions import TelegramNetworkError

    from app.agent import AgentReply, WeatherSelection
    from app.agent_audit import Decision, RequestOwner, save_weather_choice
    from app.delivery import Work
    from app.handlers.agent import format_reply

    s, q = live, inbox(live)
    await q.ingest([event(1, "/timezone UTC")])
    await q.process(41)
    normal = s.bot.session.side_effect

    async def lost(bot, method, **kw):
        if isinstance(method, SendMessage):
            raise TelegramNetworkError(method, "lost")
        return True

    s.bot.session.side_effect = lost
    if kind == "reminder":
        await q.ingest([event(2, "/remind 2090-10-10T12:00 | текст")])
        await q.process(41)
        await s.pool.execute("UPDATE pending_reminders SET expires_at=now()")
    elif kind == "weather":
        async with s.repo.session(41) as session:
            loc = await save_weather_choice(
                session.connection, RequestOwner(s.bot.id, 41, 2), "город", [1, 2]
            )
            work = await Work.direct(session, s.bot, event(2, "погода"))

            async def offer():
                return format_reply(
                    AgentReply(
                        "Где?", Decision("clarify"), selection=WeatherSelection(loc, ("a", "b"))
                    )
                )

            await work.run(s.bot, offer)
        await s.pool.execute("UPDATE weather_choices SET expires_at=now()")
    else:
        s.client.structured_arguments.return_value = {"kind": "weather"}
        s.llm.return_value = text_reply("clarify", "Какой город?")
        await q.ingest([event(2, "Какая погода?")])
        await q.process(41)
        assert (
            await s.pool.execute("UPDATE agent_clarifications SET expires_at=now()") == "UPDATE 1"
        )
    assert await s.pool.fetchval("SELECT state FROM delivery_jobs WHERE update_id=2") == "failed"
    s.bot.session.side_effect = normal
    await q.ingest([event(3, "/retry")])
    await q.process(41)
    assert sent(s)[-1].reply_markup is None and "устарел" in sent(s)[-1].text
    assert not await s.pool.fetchval("SELECT count(*) FROM delivery_jobs WHERE payload IS NOT NULL")
    assert s.llm.await_count == int(kind == "clarification")


async def test_application_poll_delivery_health_and_single_poller(
    database, unused_tcp_port_factory, endpoint, monkeypatch
):
    from dataclasses import replace
    from types import SimpleNamespace

    from aiogram.client.session.aiohttp import AiohttpSession
    from aiogram.methods import GetMe, GetUpdates, GetWebhookInfo, SendChatAction
    from aiohttp import ClientSession
    from test_llm import tool_call, tool_response

    from app import __main__ as application
    from app.config import ConfigError

    api, client = endpoint
    api["responses"] = [
        api["body"],
        tool_response([tool_call('{"kind":"ordinary"}', name="interpret_request")]),
    ]
    unused_tcp_port = unused_tcp_port_factory()
    api["body"]["choices"][0]["message"]["content"] = text_reply("respond", "Ответ").text
    settings = replace(
        database[0],
        health_port=unused_tcp_port,
        llm_base_url=client.settings.llm_base_url,
        llm_api_key="test",
    )
    stop = asyncio.Event()
    complete = asyncio.Event()
    requests = []
    messages = []

    async def transport(self, bot, method, **kw):
        if isinstance(method, GetMe):
            return SimpleNamespace(username="test")
        if isinstance(method, GetWebhookInfo):
            return SimpleNamespace(url="")
        if isinstance(method, GetUpdates):
            requests.append(method.offset)
            if method.offset is None:
                return [event(8, "Привет"), event(9, "/settings")]
            await asyncio.Event().wait()
            return []
        if isinstance(method, SendChatAction):
            return True
        if isinstance(method, SendMessage):
            messages.append(method.text)
            if method.text.startswith("Режим"):
                complete.set()
            return True
        raise AssertionError(type(method))

    monkeypatch.setattr(AiohttpSession, "make_request", transport)
    app = asyncio.create_task(application.run(settings, stop))
    try:
        async with asyncio.timeout(16):
            await complete.wait()
            with pytest.raises(ConfigError, match="Другой экземпляр"):
                await application.run(settings)
            async with ClientSession() as session:
                for path in ["health", "ready"]:
                    async with session.get(
                        f"http://127.0.0.1:{unused_tcp_port}/{path}"
                    ) as response:
                        assert (await response.json())["status"] == "ok"
                        assert response.status == 200
        assert messages[0] == "Ответ"
        assert requests == [None, 10]
        assert len(api["requests"]) == 2
        assert api["requests"][1][1]["tool_choice"]["function"]["name"] == "interpret_request"
    finally:
        stop.set()
        async with asyncio.timeout(6):
            await app


async def test_commit_failure_after_final_ack_does_not_repeat_http(live, monkeypatch):
    from app.storage import UserSession

    s, q = live, inbox(live)
    s.llm.return_value = text_reply("respond", "Ответ")
    original = UserSession.save_turn

    async def crash(session, *args, **kwargs):
        await original(session, *args, **kwargs)
        raise ConnectionError("before commit")

    await q.ingest([event(1, "Что такое граф?")])
    with monkeypatch.context() as patch:
        patch.setattr(UserSession, "save_turn", crash)
        with pytest.raises(ConnectionError):
            await q.process(41)
    assert len(sent(s)) == 1
    assert not await s.pool.fetchval("SELECT count(*) FROM assistant_turns")
    assert tuple(await s.pool.fetchrow("SELECT state,part FROM delivery_jobs")) == ("ready", 1)
    await inbox(s).process(41)
    assert len(sent(s)) == s.llm.await_count == 1
    assert await s.pool.fetchval("SELECT count(*) FROM assistant_turns") == 1
    assert await s.pool.fetchval("SELECT delivery FROM agent_decisions") == "sent"


async def test_bad_text_isolated_and_reset_erases_retry_and_weather_for_owner(live):
    from aiogram.exceptions import TelegramNetworkError

    from app.agent_audit import RequestOwner, save_weather_choice

    s, q = live, inbox(live)
    for owner in (41, 42):
        async with s.repo.session(owner) as session:
            await save_weather_choice(
                session.connection, RequestOwner(s.bot.id, owner, 1), "Город", [1, 2]
            )
    s.llm.return_value = text_reply("respond", "Старый ответ")
    normal = s.bot.session.side_effect

    async def unavailable(bot, method, **kw):
        if isinstance(method, SendMessage):
            raise TelegramNetworkError(method, "lost")
        return True

    s.bot.session.side_effect = unavailable
    await q.ingest(
        [event(1, "bad\x00row"), event(2, "Привет"), event(3, "/reset"), event(4, "/retry")]
    )
    assert await s.pool.fetchval("SELECT count(*) FROM delivery_jobs") == 3
    await q.process(41)
    assert await s.pool.fetchval("SELECT count(*) FROM delivery_jobs WHERE state='failed'") == 1
    s.bot.session.side_effect = normal
    await q.process(41)
    await q.process(41)
    assert "Нет сохранённого" in sent(s)[-1].text
    assert await s.pool.fetchval("SELECT array_agg(owner_id) FROM weather_choices") == [42]
    assert not await s.pool.fetchval("SELECT count(*) FROM delivery_jobs WHERE payload IS NOT NULL")
