"""Opt-in real LLM experiment; normal test runs never use API credits."""

import json
import os
import time
from dataclasses import replace
from datetime import datetime
from pathlib import Path
from unittest.mock import AsyncMock
from zoneinfo import ZoneInfo

import pytest
from aiogram import Bot, Dispatcher
from aiogram.methods import SendMessage
from aiogram.types import Chat, Message, Update, User
from aiohttp import ClientSession
from test_integration import database as shared_database

from app.config import Settings
from app.db import create_pool
from app.dialogue import Dialogue
from app.handlers.assistant import create_router
from app.llm import LLMClient, LLMError
from app.prompts import PROMPTS
from app.storage import Repository

database = shared_database
pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(
        os.environ.get("RUN_LLM_EXPERIMENT") != "1",
        reason="Explicit RUN_LLM_EXPERIMENT=1 is required for real LLM requests",
    ),
]
QUESTION = (
    "Объясни разницу между списком и множеством в Python. Ответ оформи четырьмя "
    "пунктами: порядок, дубликаты, проверка принадлежности, пример применения. "
    "Для каждого пункта дай одно короткое предложение."
)
ROOT = Path(__file__).resolve().parents[1]


async def test_temperature_experiment(database):
    root = ROOT
    output = root / "docs/evaluation/lab1-temperature-results.json"
    if output.exists():
        pytest.fail("Experiment results already exist; archive them before a deliberate new run")
    db_settings, _, _, _ = database
    settings = replace(
        Settings.load(root / ".env"),
        postgres_host=db_settings.postgres_host,
        postgres_port=db_settings.postgres_port,
        postgres_db=db_settings.postgres_db,
        postgres_user=db_settings.postgres_user,
        postgres_password=db_settings.postgres_password,
    )
    report = {
        "date": datetime.now(ZoneInfo("Europe/Moscow")).isoformat(),
        "model": settings.llm_model,
        "reasoning_effort": settings.llm_reasoning_effort,
        "max_output_tokens": settings.llm_max_output_tokens,
        "transport": "real handlers, real LLM, isolated PostgreSQL; simulated Telegram",
        "question": QUESTION,
        "system_prompt": PROMPTS["study"],
        "criteria_before_run": [
            "Four points in the requested order, one short sentence per point",
            "Correct treatment of order and duplicates",
            "Membership complexity with appropriate assumptions",
            "Clear examples, no obvious factual contradictions",
        ],
        "runs": [],
    }

    def save():
        pending = output.with_suffix(".pending")
        pending.write_text(
            json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        pending.replace(output)

    class RecordingClient:
        override = None
        record = None

        async def complete(self, messages, temperature):
            messages = [dict(message) for message in messages]
            if self.override is not None:
                messages[0]["content"] = self.override
            self.record = {"temperature": temperature, "messages": messages}
            started = time.monotonic()
            try:
                answer = await client.complete(messages, temperature)
                self.record.update(
                    answer=answer.text,
                    length=len(answer.text),
                    usage=answer.usage,
                    finish_reason=answer.finish_reason,
                    status="success",
                )
                return answer
            except LLMError as exc:
                self.record.update(status="error", error=exc.kind)
                raise
            finally:
                self.record["duration_seconds"] = round(time.monotonic() - started, 3)

    pool = await create_pool(settings)
    repository = Repository(pool, settings)
    bot = Bot("123456789:ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijk")
    bot.session = AsyncMock()
    try:
        await repository.initialize()
        async with ClientSession() as http:
            client = LLMClient(settings, http)
            recorder = RecordingClient()
            dispatcher = Dispatcher()
            dispatcher.include_router(create_router(repository, Dialogue(recorder, settings)))
            update_id = 0

            async def command(text):
                nonlocal update_id
                update_id += 1
                bot.session.reset_mock()
                await dispatcher.feed_update(
                    bot,
                    Update(
                        update_id=update_id,
                        message=Message(
                            message_id=update_id,
                            date=datetime.now(ZoneInfo("Europe/Moscow")),
                            chat=Chat(id=111, type="private"),
                            from_user=User(id=111, is_bot=False, first_name="Experiment"),
                            text=text,
                        ),
                    ),
                )

            async def run(kind, temperature):
                await command(f"/settings {temperature:.1f}")
                await command("/reset")
                async with repository.session(111) as session:
                    assert await session.history() == []
                    assert (await session.preferences()).temperature == temperature
                recorder.record = None
                await command(QUESTION)
                assert recorder.record is not None
                row = {"number": len(report["runs"]) + 1, "kind": kind, **recorder.record}
                row["displayed_parts"] = [
                    call.args[1].text
                    for call in bot.session.call_args_list
                    if isinstance(call.args[1], SendMessage)
                ]
                report["runs"].append(row)
                save()
                assert row["temperature"] == temperature
                assert len(row["messages"]) == 2
                assert row["messages"][-1] == {"role": "user", "content": QUESTION}
                print(
                    f"Run {row['number']}: {kind}, temperature={temperature}, "
                    f"status={row['status']}",
                    flush=True,
                )
                if row["status"] != "success":
                    pytest.fail("LLM call failed; partial results saved without fabricated answers")

            await command("/study")
            for temperature in (0.0, 0.3, 0.7, 1.0):
                for _ in range(3):
                    await run("temperature", temperature)
            recorder.override = "Ты помощник по программированию."
            await run("incomplete_instruction", 0.3)
            recorder.override = None
            await run("improved_instruction", 0.3)
    finally:
        await bot.session.close()
        await pool.close()
