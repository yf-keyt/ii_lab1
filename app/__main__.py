import argparse
import asyncio
import logging
import signal
from contextlib import suppress

import asyncpg
from aiogram import Dispatcher
from aiogram.exceptions import TelegramAPIError, TelegramUnauthorizedError
from aiogram.methods import GetUpdates
from aiohttp import ClientSession

from app.config import ConfigError, Settings
from app.db import create_pool
from app.dialogue import Dialogue
from app.handlers.assistant import create_router
from app.health import HealthState, monitor_provider, start_health_server
from app.jobs import Inbox
from app.lifecycle import drain
from app.llm import LLMClient
from app.logging_setup import configure_logging
from app.storage import Repository
from app.telegram import POLL_SERVER_TIMEOUT, create_bot

logger = logging.getLogger("app")
DRAIN_SECONDS = 55


async def poll(bot, inbox):
    offset = None
    delay = 1
    while True:
        try:
            batch = await bot(
                GetUpdates(offset=offset, timeout=POLL_SERVER_TIMEOUT, allowed_updates=["message"])
            )
        except TelegramUnauthorizedError:
            raise
        except TelegramAPIError as error:
            logger.warning("poll_error kind=%s", type(error).__name__)
            await asyncio.sleep(max(delay, getattr(error, "retry_after", 0)))
            delay = min(delay * 2, 15)
            continue
        delay = 1
        if batch:
            # Only the next getUpdates confirms receipt. Commit the entire batch first.
            await inbox.ingest(batch)
            offset = batch[-1].update_id + 1


async def serve(settings, state, bot, repo, http, stop):
    dispatcher = Dispatcher()
    dialogue = Dialogue(LLMClient(settings, http), settings)
    dispatcher.include_router(create_router(repo, dialogue, state))
    inbox = Inbox(repo, bot, dispatcher)
    state.polling_task = asyncio.create_task(poll(bot, inbox))
    state.worker = asyncio.create_task(inbox.run())
    monitor = asyncio.create_task(monitor_provider(state, settings, http))
    stopping = asyncio.create_task(stop.wait())
    state.initialized = True
    try:
        done, _ = await asyncio.wait(
            [state.polling_task, state.worker, stopping], return_when=asyncio.FIRST_COMPLETED
        )
        for task in done:
            task.result()
    finally:
        state.initialized = False
        for task in (state.polling_task, monitor, stopping):
            task.cancel()
        await asyncio.gather(state.polling_task, monitor, stopping, return_exceptions=True)
        await drain(inbox, state.worker, DRAIN_SECONDS)


async def run(settings: Settings, stop=None):
    state = HealthState(daily_limit=settings.daily_limit)
    bot = create_bot(settings)
    bot.session.middleware(state.polling)
    runner = None
    stop = stop or asyncio.Event()
    try:
        state.pool = await create_pool(settings)
        async with asyncio.timeout(30):
            me = await bot.get_me()
            webhook = await bot.get_webhook_info()
        if webhook.url:
            raise ConfigError("Удалите webhook перед запуском polling.")
        repo = Repository(state.pool, settings)
        await repo.initialize()
        async with state.pool.acquire(timeout=5) as guard:
            if not await guard.fetchval(
                "SELECT pg_try_advisory_lock(-($1::bigint + 1000000))", bot.id
            ):
                raise ConfigError("Другой экземпляр бота уже запущен.")

            def disconnected(_conn):
                stop.set()

            guard.add_termination_listener(disconnected)
            try:
                runner = await start_health_server(
                    state, settings.health_port, container=settings.container_health
                )
                logger.info("Telegram доступен. Бот @%s запускает polling.", me.username)
                async with ClientSession() as http:
                    await serve(settings, state, bot, repo, http, stop)
                if guard.is_closed():
                    raise ConnectionError("Lost polling guard")
            finally:
                if not guard.is_closed():
                    guard.remove_termination_listener(disconnected)
    finally:
        if runner:
            await runner.cleanup()
        await bot.session.close()
        if state.pool:
            try:
                async with asyncio.timeout(10):
                    await state.pool.close()
            except TimeoutError:
                state.pool.terminate()


async def supervise(settings):
    loop = asyncio.get_running_loop()
    stop = asyncio.Event()
    for sig in (signal.SIGINT, signal.SIGTERM):
        with suppress(NotImplementedError):
            loop.add_signal_handler(sig, stop.set)
    delay = 1
    while not stop.is_set():
        local_stop = asyncio.Event()

        async def watch(target):
            await stop.wait()
            target.set()

        watcher = asyncio.create_task(watch(local_stop))
        try:
            await run(settings, local_stop)
            if not stop.is_set():
                raise ConnectionError("Polling stopped")
        except (ConfigError, TelegramUnauthorizedError):
            raise
        except (
            TelegramAPIError,
            OSError,
            asyncpg.PostgresError,
            asyncpg.InterfaceError,
            ExceptionGroup,
        ) as error:
            logger.warning("service_retry kind=%s delay=%s", type(error).__name__, delay)
            with suppress(TimeoutError):
                await asyncio.wait_for(stop.wait(), delay)
            delay = min(delay * 2, 30)
        finally:
            watcher.cancel()
            await asyncio.gather(watcher, return_exceptions=True)


def main():
    parser = argparse.ArgumentParser(description="AI-ассистент студента")
    parser.add_argument("--env-file", default=".env")
    args = parser.parse_args()
    try:
        settings = Settings.load(args.env_file)
        configure_logging(settings)
        asyncio.run(supervise(settings))
    except ConfigError as exc:
        print(str(exc))
        return 1
    except KeyboardInterrupt:
        return 0
    except Exception as error:
        logger.error("startup_failed kind=%s", type(error).__name__)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
