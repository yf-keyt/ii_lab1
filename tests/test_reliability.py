import asyncio
import os
from time import monotonic

import pytest
from aiogram.exceptions import TelegramNetworkError
from aiogram.methods import SendMessage
from test_agent import SCHEDULE, calls, schedule, text_reply
from test_clarification_integration import live as live
from test_integration import database as database

from app.context import build_context, estimate_tokens
from app.health import HealthState, health_result
from app.llm import Completion, ToolCall
from app.prompts import PROMPTS

pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(os.environ.get("RUN_INTEGRATION") != "1", reason="PostgreSQL Docker"),
]


async def test_duplicate_update_does_not_repeat_model_or_reads(live):
    s = live
    s.llm.side_effect = [
        calls(SCHEDULE, ToolCall("day2", "get_schedule", {"date": "2026-10-13"})),
        Completion('{"order":"original"}', {}, "stop"),
    ] * 2
    s.client.structured_arguments.return_value = {"dates": ["2026-10-12", "2026-10-13"]}
    second = schedule()
    second.structured_content["date"] = "2026-10-13"
    s.mcp.read.return_value = (schedule(), second)
    assert (await s.send("Расписание 12 и 13 октября 2026 года", 100)).text
    duplicate = await s.send("Расписание 12 и 13 октября 2026 года", 100)
    assert s.mcp.read.await_count == 1 and s.llm.await_count == 2
    assert len(s.mcp.read.await_args.args[0]) == 2
    s.client.structured_arguments.assert_awaited_once()
    assert duplicate is None
    assert await s.pool.fetchval("SELECT count(*) FROM agent_decisions") == 1
    assert await s.pool.fetchval("SELECT count(*) FROM assistant_turns") == 1


@pytest.mark.parametrize("fail_at", [1, 2])
async def test_network_failure_retry_resumes_without_phantom_turns(live, fail_at):
    s = live
    answer = "А" * 4096 + "конец"
    s.llm.return_value = text_reply("respond", answer)
    attempts = []

    async def transport(bot, method, **kwargs):
        if isinstance(method, SendMessage):
            attempts.append(method.text)
            if len(attempts) == fail_at:
                raise TelegramNetworkError(method, "lost response")
        return True

    s.bot.session.side_effect = transport
    try:
        await s.send("Объясни множества", 51)
    except TelegramNetworkError:
        pass
    assert not await s.pool.fetchval("SELECT count(*) FROM assistant_turns")
    await s.send("Объясни множества", 51)
    assert len(attempts) == fail_at
    await s.send("/retry", 52)
    assert attempts[fail_at:] == ["А" * 4096, "конец"][fail_at - 1 :]
    assert s.llm.await_count == 1
    assert await s.pool.fetchval("SELECT assistant_text FROM assistant_turns") == answer
    await s.send("/retry", 53)
    assert "Нет сохранённого" in attempts[-1]


async def test_interruption_mid_generation_does_not_issue_another_call(live):
    s = live
    started = asyncio.Event()

    async def wait(*args):
        started.set()
        await asyncio.Event().wait()

    s.llm.side_effect = wait
    task = asyncio.create_task(s.send("Запрос", 70))
    await asyncio.wait_for(started.wait(), 5)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    s.llm.side_effect = None
    s.llm.return_value = text_reply("respond", "Не должен генерироваться")
    await s.send("Запрос", 70)
    assert s.llm.await_count == 1
    assert await s.pool.fetchval("SELECT count(*) FROM assistant_turns") == 0


async def test_large_answer_keeps_last_pair_and_previous_history(live):
    async with live.repo.session(41) as user:
        await user.save_turn("проект", "Кедр")
        await user.save_turn("дальше", "я" * 2500 + "ФИНАЛ")
        history = await user.history()
        assert len(history) == 2
        context = build_context(PROMPTS["study"], history, "продолжи", 20, 5000)
        assert context[-2]["content"].endswith("ФИНАЛ") and context[-3]["content"] == "дальше"
        assert sum(estimate_tokens(m["content"]) for m in context) <= 5000
        await user.set_mode("study")
        assert await user.history() == history


async def test_reset_forgets_drafts_and_language_preserving_settings_and_records(live):
    s = live
    await s.send("/timezone UTC", 1)
    await s.send("/translate", 2)
    s.client.complete.side_effect = [
        Completion('{"language":null,"reply":"На какой язык?"}', {}, "stop"),
        Completion('{"language":"английский","reply":"Hi"}', {}, "stop"),
    ]
    await s.send("Привет", 3)
    await s.send("на английский", 4)
    assert await s.pool.fetchval("SELECT count(*) FROM assistant_turns") == 2
    await s.send("/settings 0.7", 5)
    await s.send("/remind 2090-10-10T12:00 | текст", 6)
    await s.send("/reset", 7)
    assert await s.pool.fetchval("SELECT state FROM pending_reminders") == "cancelled"
    assert not await s.pool.fetchval("SELECT count(*) FROM assistant_turns")
    assert await s.pool.fetchval("SELECT timezone FROM assistant_users") == "UTC"
    settings = (await s.send("/settings", 8)).text
    assert "английский" not in settings and "/translate" in settings and "0.7" in settings


async def test_schema_drift_blocks_restart_and_readiness(live):
    s = live
    h = HealthState(pool=s.pool, initialized=True, polling_task=asyncio.current_task())
    h.worker = asyncio.current_task()
    h.polling.last_success_at = monotonic()
    assert (await health_result(h, readiness=True))[0] == 200
    await s.pool.execute("ALTER TABLE assistant_users RENAME temperature TO old_temperature")
    assert (await health_result(h, readiness=True))[0] == 503
    from app.migrate import MigrationError

    with pytest.raises(MigrationError):
        await s.repo.initialize()


async def test_two_proposals_for_one_day_cannot_trigger_repeated_read(live):
    s = live
    s.llm.return_value = calls(SCHEDULE, ToolCall("other", "get_schedule", SCHEDULE.arguments))
    s.client.structured_arguments.return_value = {"dates": ["2026-10-12", "2026-10-12"]}
    answer = await s.send("Расписание 12 октября", 100)
    assert "Уточните даты" in answer.text
    s.mcp.read.assert_not_awaited()
    assert await s.pool.fetchval("SELECT count(*) FROM assistant_turns") == 0
