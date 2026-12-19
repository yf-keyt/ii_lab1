import asyncio
import logging
from unittest.mock import AsyncMock

import pytest
from aiogram import Bot
from aiogram.utils.chat_action import ChatActionSender

from app.config import Settings
from app.logging_setup import configure_logging


@pytest.mark.parametrize("level", ["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"])
async def test_library_logs_do_not_expose_private_ids_and_payloads(level, capsys):
    root = logging.getLogger()
    handlers, old_level = root.handlers[:], root.level
    old_mcp = logging.getLogger("mcp").level
    root.handlers = []
    token = "123456789:ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijk"
    try:
        configure_logging(Settings(bot_token=token, postgres_password="fake", log_level=level))
        bot = Bot(token)
        bot.session = AsyncMock()
        async with ChatActionSender(bot=bot, chat_id=770000137):
            await asyncio.sleep(0.02)
        logging.getLogger("aiogram.event").critical("chat_id=770000137 private-data")
        logging.getLogger("aiohttp.client").critical("private-data")
        logging.getLogger("app.delivery").critical("worker_state")
        out = capsys.readouterr().err
        assert "770000137" not in out and "private-data" not in out and "worker_state" in out
    finally:
        for h in root.handlers:
            h.close()
        root.handlers = handlers
        root.setLevel(old_level)
        logging.getLogger("mcp").setLevel(old_mcp)


def test_startup_error_does_not_log_unfiltered_exception(monkeypatch, caplog):
    from app import __main__ as main

    async def failing(settings):
        raise RuntimeError("PRIVATE_MARKER")

    monkeypatch.setattr(main.Settings, "load", lambda *_: object())
    monkeypatch.setattr(main, "configure_logging", lambda *_: None)
    monkeypatch.setattr(main, "supervise", failing)
    monkeypatch.setattr("sys.argv", ["bot"])
    assert main.main() == 1
    assert "PRIVATE_MARKER" not in caplog.text
    assert "RuntimeError" in caplog.text
