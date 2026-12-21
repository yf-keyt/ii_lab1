import asyncio
import os
from datetime import UTC, datetime
from time import monotonic
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from aiogram import Bot, Dispatcher
from aiogram.exceptions import TelegramRetryAfter
from aiogram.methods import SendMessage
from aiogram.types import CallbackQuery, Chat, Message, Update, User
from test_integration import database as database
from test_lab3_agent import routed
from test_llm import endpoint as endpoint

from app.agent import Agent
from app.agent_mcp import MCPTools
from app.db import create_pool
from app.dialogue import Dialogue
from app.handlers.agent import create_agent_router
from app.handlers.assistant import create_router
from app.handlers.notifications import ObservePrivateDestination, create_notifications_router
from app.handlers.reminders import create_reminder_router
from app.handlers.traces import create_trace_router
from app.health import HealthState, health_result
from app.jobs import Inbox
from app.llm import Completion, LLMClient, LLMError
from app.mcp_client import Catalog
from app.mcp_server import TOOLS
from app.notifications import Notifications
from app.reminder_client import ReminderMCPClient, reminder_server_parameters
from app.reminders import ReminderActions
from app.storage import Repository
from app.supervisor import Router, Supervisor
from app.tracing import TraceStore

pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(os.environ.get("RUN_INTEGRATION") != "1", reason="PostgreSQL Docker"),
]


def receipt(method):
    if isinstance(method, SendMessage):
        return Message(
            message_id=7, date=1, chat=Chat(id=method.chat_id, type="private"), text=method.text
        )
    return True


@pytest.fixture
async def live(database):
    settings, *_ = database
    async with await create_pool(settings) as pool:
        repository = Repository(pool, settings)
        await repository.initialize()
        bot = Bot(settings.bot_token)
        bot.session = AsyncMock()
        client = AsyncMock(spec=LLMClient)
        client.settings = settings
        client.structured_arguments.return_value = {"kind": "ordinary"}
        client.complete_with_tools.return_value = routed("dialogue", "ordinary")
        mcp = AsyncMock(spec=MCPTools)
        mcp.catalog.return_value = Catalog(TOOLS, ())
        dialogue = Dialogue(client, settings)
        actions = ReminderActions(pool, settings.bot_token)
        now = datetime.now(UTC).replace(microsecond=0)
        traces = TraceStore(pool, 14)
        agent = Agent(
            dialogue,
            mcp,
            actions,
            clock=lambda: now,
            supervisor=Supervisor(Router(client)),
            traces=traces,
        )
        notify = Notifications(pool, AsyncMock())
        dispatcher = Dispatcher()
        dispatcher.update.outer_middleware(ObservePrivateDestination(notify))
        dispatcher.include_router(create_trace_router(traces))
        dispatcher.include_router(create_notifications_router(notify))
        writer = ReminderMCPClient(reminder_server_parameters(settings))
        dispatcher.include_router(create_reminder_router(actions, writer, pool))
        dispatcher.include_router(create_agent_router(repository, agent))
        dispatcher.include_router(create_router(repository, dialogue, agent))

        async def transport(bot, method, **kwargs):
            return receipt(method)

        bot.session.side_effect = transport
        yield SimpleNamespace(
            pool=pool,
            llm=client.complete,
            client=client,
            bot=bot,
            repo=repository,
            dispatcher=dispatcher,
            mcp=mcp,
            notify=notify,
        )
        await bot.session.close()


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
    health = HealthState(
        pool=s.pool,
        initialized=True,
        bot_id=s.bot.id,
        notifications=task,
        worker=task,
        polling_task=task,
    )
    health.polling.last_success_at = monotonic()
    return Inbox(s.repo, s.bot, s.dispatcher, health)


def sent(s):
    return [c.args[1] for c in s.bot.session.await_args_list if isinstance(c.args[1], SendMessage)]


async def test_crash_in_send_is_not_replayed_until_owner_retry(live):
    s, q = live, inbox(live)
    s.llm.return_value = Completion("Полный ответ", {}, "stop")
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
    s.llm.return_value = Completion("Ответ", {}, "stop")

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
        return Completion("Ответ", {}, "stop")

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
        return receipt(method)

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
    await q.ingest([event(3, "/why")])
    await q.process(41)
    assert "исчерпан лимит запросов к модели" in sent(s)[-1].text


@pytest.mark.parametrize("kind", ["reminder", "clarification", "weather"])
async def test_retry_expired_action_never_reissues_stale_question_or_button(live, kind):
    from aiogram.exceptions import TelegramNetworkError

    from app.agent_audit import Decision, RequestOwner, save_weather_choice
    from app.agent_reply import AgentReply, WeatherSelection
    from app.handlers.agent import format_reply
    from app.replies import Work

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
        s.client.complete_with_tools.return_value = routed("clarify", "ambiguous")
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
    assert s.client.complete_with_tools.await_count == int(kind == "clarification")


async def test_application_poll_delivery_health_and_single_poller(
    database, unused_tcp_port_factory, endpoint, monkeypatch
):
    from dataclasses import replace
    from types import SimpleNamespace

    from aiogram.client.session.aiohttp import AiohttpSession
    from aiogram.methods import GetMe, GetUpdates, GetWebhookInfo, SendChatAction
    from aiohttp import ClientSession

    from app import __main__ as application
    from app.config import ConfigError

    api, client = endpoint
    unused_tcp_port = unused_tcp_port_factory()
    api["body"]["choices"][0]["message"]["content"] = Completion("Ответ", {}, "stop").text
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
                return [event(7, "/review"), event(8, "Привет"), event(9, "/settings")]
            await asyncio.Event().wait()
            return []
        if isinstance(method, SendChatAction):
            return True
        if isinstance(method, SendMessage):
            messages.append(method.text)
            if "temperature" in method.text:
                complete.set()
            return receipt(method)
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
        assert messages[1] == "Ответ"
        assert requests == [None, 10]
        assert len(api["requests"]) == 1
    finally:
        stop.set()
        async with asyncio.timeout(6):
            await app


async def test_commit_failure_after_final_ack_does_not_repeat_http(live, monkeypatch):
    from app.storage import UserSession

    s, q = live, inbox(live)
    s.llm.return_value = Completion("Ответ", {}, "stop")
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
    s.llm.return_value = Completion("Старый ответ", {}, "stop")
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


def private_event(number, value, chat_id, *, callback=False):
    update = event(number, value, callback=callback)
    message = update.callback_query.message if callback else update.message
    chat = Chat(id=chat_id, type="private")
    message = message.model_copy(update={"chat": chat})
    if callback:
        return Update(
            update_id=number,
            callback_query=update.callback_query.model_copy(update={"message": message}),
        )
    return Update(update_id=number, message=message)


async def test_city_selection_preserves_destination_and_retry_never_repeats_write(live):
    from aiogram.methods import AnswerCallbackQuery
    from test_weather import KAZAN

    from app.weather import Place

    s, q = live, inbox(live)
    place = Place.model_validate(KAZAN)
    s.notify.weather.find_places.return_value = [place]
    s.notify.weather.resolve.return_value = place
    await q.ingest([private_event(1, "/city Казань", 9141)])
    await inbox(s).process(41)
    assert len(sent(s)) == 1 and sent(s)[0].chat_id == 9141
    assert (
        await s.pool.fetchval("SELECT destination_observed_at FROM notification_preferences")
    ).timestamp() == 1
    key = sent(s)[0].reply_markup.inline_keyboard[0][0].callback_data
    await q.ingest([private_event(2, key, 9142, callback=True)])
    await q.process(41)
    s.notify.weather.resolve.assert_not_called()
    original = s.bot.session.side_effect

    async def lost(bot, method, **kwargs):
        if isinstance(method, (AnswerCallbackQuery, SendMessage)):
            raise TimeoutError
        return receipt(method)

    s.bot.session.side_effect = lost
    click = private_event(3, key, 9141, callback=True)
    await asyncio.gather(q.ingest([click]), q.ingest([click]))
    await inbox(s).process(41)
    assert await s.pool.fetchval("SELECT city_id FROM notification_preferences") == place.id
    s.bot.session.side_effect = original
    await q.ingest([private_event(4, "/retry", 9142), private_event(5, "/retry", 9141)])
    await q.process(41)
    assert "Нет сохранённого" in sent(s)[-1].text
    await q.process(41)
    assert "Город сохранён" in sent(s)[-1].text and sent(s)[-1].chat_id == 9141
    assert s.notify.weather.resolve.await_count == 1
    assert await s.pool.fetchval("SELECT count(*) FROM outbound_events") == 0


@pytest.mark.parametrize("fail_at", [1, 2])
async def test_partial_delivery_resumes_after_restart_and_marks_history_once(live, fail_at):
    s, q = live, inbox(live)
    answer = "А" * 4096 + "конец"
    s.llm.return_value = Completion(answer, {}, "stop")
    attempts = []

    async def transport(bot, method, **kwargs):
        if isinstance(method, SendMessage):
            attempts.append(method.text)
            if len(attempts) == fail_at:
                raise TimeoutError
        return receipt(method)

    s.bot.session.side_effect = transport
    await q.ingest([event(1, "Расскажи о Python")])
    await q.process(41)
    assert not await s.pool.fetchval("SELECT count(*) FROM assistant_turns")
    assert await s.pool.fetchval("SELECT part FROM delivery_jobs") == fail_at - 1
    q = inbox(s)
    await q.ingest(
        [event(1, "дубль"), event(2, "/retry"), event(3, "/retry"), event(4, "/trace last")]
    )
    await q.process(41)
    assert attempts[fail_at:] == ["А" * 4096, "конец"][fail_at - 1 :]
    await q.process(41)
    assert "Нет сохранённого" in attempts[-1]
    await q.process(41)
    assert "Трасса " in attempts[-1]
    assert s.llm.await_count == s.client.complete_with_tools.await_count == 1
    assert await s.pool.fetchval("SELECT array_agg(assistant_text) FROM assistant_turns") == [
        answer
    ]
    assert await s.pool.fetchval("SELECT count(*) FROM traces") == 1


async def test_corrupt_payload_cannot_block_following_update(live):
    s, q = live, inbox(live)
    await q.ingest([event(1, "вопрос"), event(2, "/settings")])
    await s.pool.execute("""UPDATE delivery_jobs SET state='ready',body=NULL,
        payload='{"parts":[]}' WHERE update_id=1""")
    await q.process(41)
    await q.process(41)
    assert "прервалась" in sent(s)[0].text
    assert "temperature" in sent(s)[1].text
    assert await s.pool.fetchval("SELECT count(*) FROM assistant_turns") == 0
    s.llm.assert_not_called()


async def test_generation_interrupted_never_reissues_model_request(live):
    s, q = live, inbox(live)
    entered = asyncio.Event()

    async def hang(*args, **kwargs):
        entered.set()
        await asyncio.Event().wait()

    s.llm.side_effect = hang
    await q.ingest([event(1, "вопрос")])
    task = asyncio.create_task(q.process(41))
    await asyncio.wait_for(entered.wait(), 5)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    await inbox(s).process(41)
    assert s.llm.await_count == 1 and "прервалась" in sent(s)[0].text
    assert await s.pool.fetchval("SELECT count(*) FROM assistant_turns") == 0


async def test_invalid_receipts_do_not_commit_language_and_health_detects_backlog(live):
    s, q = live, inbox(live)
    s.llm.return_value = Completion('{"language":"английский","reply":"Hello"}', {}, "stop")
    normal = s.bot.session.side_effect

    async def invalid(bot, method, **kwargs):
        if isinstance(method, SendMessage) and method.text == "Hello":
            return receipt(method).model_copy(update={"message_id": 0})
        return receipt(method)

    s.bot.session.side_effect = invalid
    await q.ingest([event(1, "/translate Привет по английски"), event(2, "/settings")])
    await q.process(41)
    assert await s.pool.fetchval("SELECT translation_language FROM assistant_users") is None
    s.bot.session.side_effect = normal
    await q.process(41)
    for check in (q.health.llm, q.health.mcp):
        check.record("ok")
    code, body = await health_result(q.health)
    assert code == 503 and body["retryable_replies"] == 1 and body["answer"] == "failed"
    assert body["delivery"] == "ok"
    assert (await health_result(q.health, readiness=True))[0] == 200
    await q.ingest([event(3, "/retry")])
    await q.process(41)
    assert sent(s)[-1].text == "Hello"
    assert await s.pool.fetchval("SELECT translation_language FROM assistant_users") == "английский"
    assert (await health_result(q.health))[0] == 200
    assert s.llm.await_count == 1
    await s.pool.execute("ALTER TABLE delivery_jobs DROP COLUMN message_date")
    assert (await health_result(q.health, readiness=True))[0] == 503


async def test_restart_database_with_unacknowledged_tail_and_duplicate_batch(database, live):
    _, docker, ready, name = database
    s, q = live, inbox(live)
    s.llm.return_value = Completion("Я" * 4096 + "конец", {}, "stop")
    batch = [event(1, "Расскажи о Python"), event(2, "/retry")]
    await q.ingest(batch)
    original = s.bot.session.side_effect

    async def lost(bot, method, **kwargs):
        if isinstance(method, SendMessage) and method.text == "конец":
            raise TimeoutError
        return receipt(method)

    s.bot.session.side_effect = lost
    await q.process(41)
    await asyncio.to_thread(docker, "stop", name)
    assert (await health_result(q.health, readiness=True))[0] == 503
    await asyncio.to_thread(docker, "start", name)
    await asyncio.to_thread(ready)
    s.bot.session.side_effect = original
    await s.repo.initialize()
    restarted = inbox(s)
    await restarted.ingest(batch)
    await restarted.process(41)
    assert [m.text for m in sent(s)] == ["Я" * 4096, "конец", "конец"]
    assert s.llm.await_count == 1 and s.client.complete_with_tools.await_count == 1
    assert await s.pool.fetchval("SELECT count(*) FROM assistant_turns") == 1
    assert not await s.pool.fetchval("SELECT count(*) FROM delivery_jobs WHERE state<>'done'")


async def test_city_card_expiry_and_concurrent_retry_workers(live):
    from test_weather import KAZAN

    from app.storage import BusyError
    from app.weather import Place

    s, q = live, inbox(live)
    s.notify.weather.find_places.return_value = [Place.model_validate(KAZAN)]
    original = s.bot.session.side_effect

    async def bad_address(bot, method, **kwargs):
        return receipt(method).model_copy(update={"chat": Chat(id=999, type="private")})

    s.bot.session.side_effect = bad_address
    await q.ingest([event(1, "/city Казань"), event(2, "/retry"), event(3, "/retry")])
    await q.process(41)
    assert await s.pool.fetchval("SELECT state FROM delivery_jobs WHERE update_id=1") == "failed"
    await s.pool.execute("UPDATE notification_city_choices SET expires_at=now()")
    entered, release = asyncio.Event(), asyncio.Event()

    async def delayed(bot, method, **kwargs):
        entered.set()
        await release.wait()
        return receipt(method)

    s.bot.session.side_effect = delayed
    task = asyncio.create_task(q.process(41))
    try:
        await asyncio.wait_for(entered.wait(), 5)
        with pytest.raises(BusyError):
            await inbox(s).process(41)
    finally:
        release.set()
        await task
    assert "устарел" in sent(s)[-1].text and sent(s)[-1].reply_markup is None
    s.bot.session.side_effect = original
    await q.process(41)
    assert "Нет сохранённого" in sent(s)[-1].text
    assert s.notify.weather.find_places.await_count == 1
    assert await s.pool.fetchval("SELECT city_id FROM notification_preferences") is None


async def test_callback_ack_decode_failure_does_not_cancel_reminder_and_retry_is_read_only(live):
    from aiogram.exceptions import ClientDecodeError
    from aiogram.methods import AnswerCallbackQuery

    s, q = live, inbox(live)
    await q.ingest([event(1, "/timezone UTC"), event(2, "/remind 2090-10-10T12:00 | текст")])
    await q.process(41)
    await q.process(41)
    key = sent(s)[-1].reply_markup.inline_keyboard[0][0].callback_data
    await q.ingest([event(3, key, callback=True), event(4, "/retry")])
    original = s.bot.session.side_effect

    async def lost(bot, method, **kwargs):
        if isinstance(method, AnswerCallbackQuery):
            raise ClientDecodeError("bad", ValueError(), "unreadable")
        raise TimeoutError

    s.bot.session.side_effect = lost
    await q.process(41)
    assert q.health.mcp.snapshot() == "ok"
    assert await s.pool.fetchval("SELECT count(*) FROM reminders") == 1
    assert (
        await s.pool.fetchval("SELECT delivery FROM agent_decisions WHERE update_id=3") == "failed"
    )
    s.bot.session.side_effect = original
    await inbox(s).process(41)
    assert "Напоминание сохранено." in sent(s)[-1].text
    assert await s.pool.fetchval("SELECT count(*) FROM agent_decisions WHERE action='confirm'") == 1
    assert await s.pool.fetchval("SELECT delivery FROM agent_decisions WHERE update_id=3") == "sent"


async def test_backoff_boundaries_and_newer_answer_invalidates_retry(live):
    s, q = live, inbox(live)
    delays = {41: 0, 42: 1, 43: 60, 44: 61}

    async def transport(bot, method, **kwargs):
        if isinstance(method, SendMessage):
            raise TelegramRetryAfter(method, "slow", retry_after=delays[method.chat_id])
        return receipt(method)

    original = s.bot.session.side_effect
    s.llm.return_value = Completion("Ответ", {}, "stop")
    s.bot.session.side_effect = transport
    await q.ingest([event(owner, "Что такое граф?", owner) for owner in delays])
    await asyncio.gather(*(q.process(owner) for owner in delays))
    rows = await s.pool.fetch("SELECT owner_id,state,attempts FROM delivery_jobs")
    assert {r[0]: (r[1], r[2]) for r in rows} == {
        41: ("failed", 0),
        42: ("ready", 1),
        43: ("ready", 1),
        44: ("failed", 0),
    }
    s.bot.session.side_effect = original
    await q.ingest([event(50, "Новый вопрос"), event(51, "/retry")])
    await q.process(41)
    await q.process(41)
    assert "Нет сохранённого" in sent(s)[-1].text
    assert await s.pool.fetchval("SELECT user_text FROM assistant_turns") == "Новый вопрос"
    assert await s.pool.fetchval("SELECT count(*) FROM delivery_jobs WHERE state='failed'") == 1


async def test_supervisor_restores_polling_after_database_restart_without_replaying(
    database, unused_tcp_port, monkeypatch
):
    """Restart only the fixture's PostgreSQL. Reintroduce the previously acknowledged batch."""
    import signal
    from dataclasses import replace

    from aiogram.client.session.aiohttp import AiohttpSession
    from aiogram.methods import GetMe, GetUpdates, GetWebhookInfo
    from aiohttp import ClientSession

    from app import __main__ as application
    from app.replies import Work

    settings, docker, ready, name = database
    settings = replace(settings, health_port=unused_tcp_port)
    callbacks = {}
    monkeypatch.setattr(asyncio.get_running_loop(), "add_signal_handler", callbacks.__setitem__)
    first, second = asyncio.Event(), asyncio.Event()
    messages = []
    starts = 0

    async def transport(self, bot, method, **kwargs):
        nonlocal starts
        if isinstance(method, GetMe):
            starts += 1
            return SimpleNamespace(username="test")
        if isinstance(method, GetWebhookInfo):
            return SimpleNamespace(url="")
        if isinstance(method, GetUpdates):
            if method.offset is None:
                batch = [event(1, "/settings")]
                if starts > 1:
                    batch.append(event(2, "/notifications"))
                return batch
            await asyncio.Event().wait()
        if isinstance(method, SendMessage):
            messages.append(method.text)
            return receipt(method)
        raise AssertionError(type(method))

    deliver = Work.deliver

    async def committed(work, bot, reply):
        await deliver(work, bot, reply)
        (first if work.row["update_id"] == 1 else second).set()

    monkeypatch.setattr(Work, "deliver", committed)
    monkeypatch.setattr(AiohttpSession, "make_request", transport)
    app = asyncio.create_task(application.supervise(settings))
    try:
        async with asyncio.timeout(50):
            await first.wait()
            await asyncio.to_thread(docker, "stop", name)
            await asyncio.to_thread(docker, "start", name)
            await asyncio.to_thread(ready)
            await second.wait()
            assert starts >= 2
            assert len(messages) == 2 and "temperature" in messages[0] and "Город" in messages[1]
            async with ClientSession() as session:
                url = f"http://127.0.0.1:{unused_tcp_port}"
                async with session.get(url + "/ready") as response:
                    assert response.status == 200
                async with session.get(url + "/health") as response:
                    assert (
                        response.status == 503 and (await response.json())["status"] == "unverified"
                    )
    finally:
        if signal.SIGTERM in callbacks:
            callbacks[signal.SIGTERM]()
        else:
            app.cancel()
        async with asyncio.timeout(10):
            await app
