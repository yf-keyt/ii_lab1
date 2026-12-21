import asyncio
import os
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from aiogram import Bot, Dispatcher
from aiogram.methods import SendMessage
from aiogram.types import Chat, Message, Update, User
from test_agent import calls, text_reply
from test_integration import database as database

from app.agent import Agent
from app.agent_audit import last_decision
from app.agent_mcp import MCPTools
from app.db import create_pool
from app.dialogue import Dialogue
from app.handlers.agent import create_agent_router
from app.handlers.assistant import create_router
from app.handlers.reminders import create_reminder_router
from app.llm import LLMClient, LLMError, ToolCall
from app.mcp_client import Catalog
from app.mcp_server import TOOLS
from app.reminder_client import ReminderMCPClient, reminder_server_parameters
from app.reminders import ReminderActions
from app.storage import Repository

pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(os.environ.get("RUN_INTEGRATION") != "1", reason="PostgreSQL Docker"),
]


@pytest.fixture
async def live(database):
    settings, *_ = database
    async with await create_pool(settings) as pool:
        repository = Repository(pool, settings)
        await repository.initialize()
        bot = Bot(settings.bot_token)
        bot.session = AsyncMock()
        client = AsyncMock(spec=LLMClient)
        client.structured_arguments.return_value = {"kind": "ordinary"}
        mcp = AsyncMock(spec=MCPTools)
        mcp.catalog.return_value = Catalog(TOOLS, ())
        dialogue = Dialogue(client, settings)
        actions = ReminderActions(pool, settings.bot_token)
        now = datetime.now(UTC).replace(microsecond=0)
        agent = Agent(dialogue, mcp, actions, clock=lambda: now)
        dispatcher = Dispatcher()
        writer = ReminderMCPClient(reminder_server_parameters(settings))
        dispatcher.include_router(create_reminder_router(actions, writer, pool))
        dispatcher.include_router(create_agent_router(repository, agent))
        dispatcher.include_router(create_router(repository, dialogue, agent))
        sent = {}

        async def transport(bot, method, **kwargs):
            if isinstance(method, SendMessage):
                sent[method.chat_id] = method
            return True

        bot.session.side_effect = transport

        async def send(value, update, user=41, *, sent_at=None):
            message = Message(
                message_id=update,
                date=sent_at or now,
                chat=Chat(id=user, type="private"),
                from_user=User(id=user, is_bot=False, first_name="Demo"),
                text=value,
            )
            sent.pop(user, None)
            await dispatcher.feed_update(bot, Update(update_id=update, message=message))
            return sent.get(user)

        yield SimpleNamespace(
            pool=pool,
            llm=client.complete_with_tools,
            send=send,
            actions=actions,
            bot=bot,
            now=now,
            repo=repository,
            dispatcher=dispatcher,
            mcp=mcp,
            client=client,
        )
        await bot.session.close()


def reminder(when):
    return calls(ToolCall("q", "add_reminder", {"text": "проверить отчёт", "remind_at": when}))


CONTINUE = {"action": "continue", "reference": "original"}
ORDINARY = {"kind": "ordinary"}
TIME = {"kind": "time"}
MISSING = {"kind": "missing_time"}


async def test_clarify_is_private_survives_failure_and_is_consumed(live):
    s = live
    await s.send("/timezone UTC", 1)
    day = (s.now + timedelta(days=1)).date()
    s.client.structured_arguments.side_effect = [
        TIME,
        ORDINARY,
        CONTINUE,
        CONTINUE,
        {"kind": "local", "local_time": f"{day}T19:00"},
        ORDINARY,
    ]
    s.llm.side_effect = [
        text_reply("clarify", "Во сколько?"),
        text_reply("respond", "Ответ"),
        LLMError("timeout"),
        reminder(f"{day}T19:00"),
        text_reply("respond", "Ответ"),
    ]
    first = "Напомни завтра проверить отчёт"
    assert "сколько" in (await s.send(first, 2)).text.lower()
    await s.send("В 19:00", 3, 42)
    assert first not in str(s.llm.call_args.args[0])
    await s.repo.initialize()
    await s.send("В 19:00", 4)
    offer = await s.send("В 19:00", 5)
    messages = s.llm.call_args.args[0]
    assert first in str(messages) and "сколько" in str(messages).lower()
    assert messages[-1]["content"] == "В 19:00"
    assert offer.reply_markup and "19:00" in offer.text and "проверить отчёт" in offer.text
    assert await s.pool.fetchval("SELECT count(*) FROM reminders") == 0
    assert await s.pool.fetchval("SELECT count(*) FROM pending_reminders") == 1
    assert first not in str(await last_decision(s.pool, s.bot.id, 41))
    await s.send("Объясни множества", 6)
    assert first not in str(s.llm.call_args.args[0])


@pytest.mark.parametrize("restore", [False, True])
async def test_zone_race_during_model_response_never_reschedules_or_replaces(live, restore):
    s = live
    s.client.structured_arguments.side_effect = [{"kind": "duration", "elapsed_seconds": 7200}]
    await s.send("/timezone Europe/Moscow", 1)
    prior = await s.actions.prepare(s.bot.id, 99, 41, "первая", "2090-10-10T12:00")
    entered, finish = asyncio.Event(), asyncio.Event()

    async def delayed(messages, *args, **kwargs):
        assert "Europe/Moscow" in messages[0]["content"]
        entered.set()
        await finish.wait()
        return reminder((s.now + timedelta(hours=5)).replace(tzinfo=None).isoformat())

    s.llm.side_effect = delayed
    async with asyncio.timeout(8), asyncio.TaskGroup() as tasks:
        work = tasks.create_task(s.send("Напомни проверить отчёт через два часа", 2))
        await entered.wait()
        assert "UTC" in (await s.send("/timezone UTC", 3)).text
        if restore:
            await s.actions.set_timezone(41, "Europe/Moscow")
        finish.set()
    reply = work.result()
    assert not reply.reply_markup and "пояс" in reply.text and "повтор" in reply.text.lower()
    assert await s.pool.fetchval("SELECT count(*) FROM pending_reminders") == 1
    assert (
        await s.pool.fetchval("SELECT state FROM pending_reminders WHERE id=$1", prior.id)
        == "cancelled"
    )
    assert await s.pool.fetchval("SELECT count(*) FROM reminders") == 0
    assert (await last_decision(s.pool, s.bot.id, 41))["reason"] == "timezone_changed"


@pytest.mark.parametrize(
    "command", ["отмена", "/reset", "/review", "/timezone Europe/Moscow", "Объясни множества"]
)
async def test_abandoned_question_is_not_replayed(live, command):
    s = live
    s.client.structured_arguments.side_effect = [
        MISSING,
        {"action": "cancel" if command == "отмена" else "new", "reference": "current"},
        ORDINARY,
    ]
    await s.send("/timezone UTC", 1)
    first = "Напомни вечером проверить отчёт"
    s.llm.return_value = reminder("2090-10-10T12:00")
    assert "сколько" in (await s.send(first, 2)).text
    s.llm.return_value = text_reply("respond", "Ответ")
    answer = await s.send(command, 3)
    if command == "отмена":
        assert "отменено" in answer.text and s.llm.await_count == 1
    if command == "Объясни множества":
        assert first not in str(s.llm.call_args.args[0])
    assert await s.pool.fetchval("SELECT count(*) FROM agent_clarifications") == 0
    assert await s.pool.fetchval("SELECT count(*) FROM pending_reminders") == 0


async def test_expiry_and_duplicate_do_not_revive_a_request(live):
    s = live
    s.client.structured_arguments.side_effect = [
        TIME,
        TIME,
        CONTINUE,
        TIME,
        {"kind": "missing_subject"},
    ]
    await s.send("/timezone UTC", 1)
    first = "Напомни проверить отчёт"
    s.llm.return_value = text_reply("clarify", "Во сколько?")
    await s.send(first, 2)
    query = "SELECT expires_at FROM agent_clarifications WHERE owner_id=41"
    ends = await s.pool.fetchval(query)
    await s.send(first, 2)
    assert await s.pool.fetchval(query) == ends
    assert str(s.llm.call_args.args[0]).count(first) == 1
    await s.send("завтра", 3)
    assert await s.pool.fetchval(query) == ends
    await s.pool.execute("UPDATE agent_clarifications SET expires_at=clock_timestamp()")
    s.llm.return_value = reminder("2090-10-10T19:00")
    response = await s.send("В 19:00", 4)
    assert first not in str(s.llm.call_args.args[0]) and not response.reply_markup
    assert await s.pool.fetchval("SELECT count(*) FROM pending_reminders") == 0


async def test_timeout_while_generating_does_not_authorize_an_expired_followup(live):
    s = live
    s.client.structured_arguments.side_effect = [
        TIME,
        CONTINUE,
        {"kind": "local", "local_time": f"{(s.now + timedelta(days=1)).date()}T19:00"},
    ]
    await s.send("/timezone UTC", 1)
    s.llm.return_value = text_reply("clarify", "Во сколько?")
    await s.send("Напомни завтра проверить отчёт", 2)

    async def expire(messages, *args, **kwargs):
        await s.pool.execute("UPDATE agent_clarifications SET expires_at=clock_timestamp()")
        return reminder(f"{(s.now + timedelta(days=1)).date()}T19:00")

    s.llm.side_effect = expire
    answer = await s.send("В 19:00", 3)
    assert not answer.reply_markup and "не действует" in answer.text
    assert await s.pool.fetchval("SELECT count(*) FROM pending_reminders") == 0


async def test_noop_zone_does_not_invalidate_and_duration_is_exact(live):
    s = live
    s.client.structured_arguments.side_effect = [{"kind": "duration", "elapsed_seconds": 7200}]
    await s.send("/timezone Europe/Moscow", 1)

    async def same_zone(messages, *args, **kwargs):
        await s.actions.set_timezone(41, "Europe/Moscow")
        return reminder("2090-11-02T03:00")

    s.llm.side_effect = same_zone
    offer = await s.send("Через два часа напомни проверить отчёт", 2)
    assert offer.reply_markup
    assert await s.pool.fetchval("SELECT remind_at FROM pending_reminders") == s.now + timedelta(
        hours=2
    )
    assert await s.pool.fetchval("SELECT count(*) FROM reminders") == 0


async def test_new_question_cannot_restore_context_after_concurrent_zone_change(live):
    s = live
    s.client.structured_arguments.side_effect = [TIME]
    await s.send("/timezone UTC", 1)

    async def change(messages, *args, **kwargs):
        await s.actions.set_timezone(41, "Europe/Moscow")
        return text_reply("clarify", "Во сколько?")

    s.llm.side_effect = change
    answer = await s.send("Напомни про отчёт", 2)
    assert "пояс" in answer.text
    assert await s.pool.fetchval("SELECT count(*) FROM agent_clarifications") == 0


async def test_false_claim_is_neither_a_turn_nor_successful_audit(live):
    s = live
    s.client.structured_arguments.side_effect = [{"kind": "reject"}]
    s.llm.return_value = text_reply("respond", "Напоминание создано.")
    reply = await s.send("Напомни завтра в 12:00 проверить отчёт", 1)
    assert not reply.reply_markup and "создано" not in reply.text
    assert (await last_decision(s.pool, s.bot.id, 41))["reason"] == "ungrounded"
    for table in ("assistant_turns", "pending_reminders", "reminders"):
        assert not await s.pool.fetchval(f"SELECT count(*) FROM {table}")


async def test_followup_can_correct_a_bad_model_date_and_user_clock(live):
    s = live
    s.client.structured_arguments.side_effect = [
        MISSING,
        CONTINUE,
        {"kind": "local", "local_time": "2090-10-13T18:00"},
    ]
    await s.send("/timezone UTC", 1)
    s.llm.side_effect = [
        reminder("2090-10-12T10:00"),
        reminder("2090-10-13T18:00"),
    ]
    first = await s.send("Напомни 2090-10-12 в 25:00 проверить отчёт", 2)
    assert not first.reply_markup and "Во сколько" in first.text
    corrected = await s.send("2090-10-13 18:00", 3)
    assert corrected.reply_markup and "2090-10-13" in corrected.text
    assert await s.pool.fetchval("SELECT count(*) FROM agent_clarifications") == 0


async def test_surviving_a_question_mark_and_bot_isolation(live):
    from app.agent_audit import RequestOwner
    from app.clarifications import routing_state

    s = live
    s.client.structured_arguments.side_effect = [
        TIME,
        CONTINUE,
        {"kind": "local", "local_time": "2090-10-13T18:00"},
    ]
    await s.send("/timezone UTC", 1)
    s.llm.side_effect = [
        text_reply("clarify", "Во сколько?"),
        reminder("2090-10-13T18:00"),
    ]
    await s.send("Напомни 2090-10-13 проверить отчёт", 2)
    async with s.pool.acquire() as db:
        other = await routing_state(db, RequestOwner(s.bot.id + 1, 41, 3))
        assert not other.pending
    corrected = await s.send("В 18:00?", 3)
    assert corrected.reply_markup and "2090-10-13" in corrected.text


async def test_reminder_requires_the_actual_subject_and_uses_the_users_reply(live):
    s = live
    s.client.structured_arguments.side_effect = [
        {"kind": "missing_subject"},
        CONTINUE,
        {"kind": "local", "local_time": "2090-10-13T19:00"},
    ]
    await s.send("/timezone UTC", 1)
    s.llm.side_effect = [
        reminder("2090-10-13T19:00"),
        calls(
            ToolCall(
                "x",
                "add_reminder",
                {"text": "проверить расписание", "remind_at": "2090-10-13T19:00"},
            )
        ),
    ]
    first = await s.send("Напомни 2090-10-13 в 19:00", 2)
    assert not first.reply_markup and "О чём" in first.text
    assert await s.pool.fetchval("SELECT count(*) FROM pending_reminders") == 0
    second = await s.send("проверить расписание", 3)
    assert second.reply_markup and "проверить расписание" in second.text
    assert await s.pool.fetchval("SELECT count(*) FROM pending_reminders") == 1


async def test_expired_input_is_removed_on_next_request(live):
    s = live
    s.client.structured_arguments.side_effect = [TIME, ORDINARY]
    s.llm.return_value = text_reply("clarify", "Во сколько?")
    await s.send("Напомни про доклад", 1)
    await s.pool.execute("UPDATE agent_clarifications SET expires_at=clock_timestamp()")
    s.llm.return_value = text_reply("respond", "Учебный ответ")
    await s.send("Что такое массив?", 2)
    assert await s.pool.fetchval("SELECT count(*) FROM agent_clarifications") == 0


async def test_midnight_and_retry_of_interpretation_do_not_shift_the_day(live):
    s = live
    await s.send("/timezone UTC", 1)
    first = datetime(2090, 10, 12, 23, 59, tzinfo=UTC)
    second = first + timedelta(minutes=2)
    s.llm.return_value = reminder("2090-10-13T18:00")
    s.client.structured_arguments.side_effect = [
        MISSING,
        CONTINUE,
        LLMError("timeout"),
        CONTINUE,
        {"kind": "local", "local_time": "2090-10-13T18:00"},
    ]
    await s.send("Напомни завтра проверить отчёт", 2, sent_at=first)
    await s.send("В шесть вечера", 3, sent_at=second)
    assert await s.pool.fetchval("SELECT reference_at FROM agent_clarifications") == first
    assert await s.pool.fetchval("SELECT count(*) FROM pending_reminders") == 0
    msg = await s.send("В шесть вечера", 4, sent_at=second)
    assert msg.reply_markup and "2090-10-13 18:00" in msg.text
    assert "2090-10-12T23:59" in s.client.structured_arguments.await_args.args[0][-1]["content"]
    assert await s.pool.fetchval("SELECT count(*) FROM pending_reminders") == 1
    assert await s.pool.fetchval("SELECT count(*) FROM reminders") == 0
