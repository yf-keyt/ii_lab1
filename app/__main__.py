import argparse
import asyncio
import logging
import signal
from contextlib import suppress

import asyncpg
from aiogram import Dispatcher
from aiogram.exceptions import ClientDecodeError, TelegramAPIError, TelegramUnauthorizedError
from aiohttp import ClientSession

from app.agent import Agent
from app.agent_mcp import MCPTools, server_parameters
from app.briefing import DailyBriefing
from app.config import ConfigError, Settings
from app.db import create_pool
from app.delivery import STOP_TIMEOUT, NotificationDelivery
from app.dialogue import Dialogue
from app.handlers.agent import create_agent_router
from app.handlers.assistant import create_router
from app.handlers.notifications import ObservePrivateDestination, create_notifications_router
from app.handlers.reminders import create_reminder_router
from app.handlers.traces import create_trace_router
from app.health import HealthState, start_health_server
from app.jobs import Inbox, poll
from app.lifecycle import drain
from app.llm import LLMClient
from app.logging_setup import configure_logging
from app.mcp_client import DiscoveryError
from app.notifications import Notifications
from app.outbound import OutboundQueue
from app.reminder_client import ReminderMCPClient, reminder_server_parameters
from app.reminders import ReminderActions
from app.storage import Repository
from app.supervisor import Router, Supervisor
from app.telegram import create_bot
from app.tracing import DB_ERRORS, PRUNE_INTERVAL, TraceStore
from app.weather import Weather

logger = logging.getLogger("app")
DRAIN_SECONDS = 55


async def cleanup_history(traces: TraceStore, notifications: Notifications) -> None:
    while True:
        for cleanup in (traces.prune_batches, notifications.prune_choices):
            try:
                await cleanup()
            except DB_ERRORS:
                logger.warning("history_cleanup_failed operation=%s", cleanup.__name__)
        await asyncio.sleep(PRUNE_INTERVAL)


async def serve(settings, state, bot, repo, http, stop):
    dispatcher = Dispatcher()
    dialogue = Dialogue(LLMClient(settings, http, observation=state.llm), settings)
    mcp = MCPTools(server_parameters(settings), observation=state.mcp)
    with suppress(DiscoveryError):
        await mcp.catalog()
    actions = ReminderActions(state.pool, settings.bot_token)
    traces = TraceStore(state.pool, settings.trace_retention_days)
    notifications = Notifications(state.pool, Weather(http))
    agent = Agent(
        dialogue, mcp, actions, supervisor=Supervisor(Router(dialogue.client)), traces=traces
    )
    dispatcher.update.outer_middleware(ObservePrivateDestination(notifications))
    dispatcher.include_router(create_trace_router(traces))
    dispatcher.include_router(create_notifications_router(notifications))
    dispatcher.include_router(
        create_reminder_router(
            actions, ReminderMCPClient(reminder_server_parameters(settings)), state.pool
        )
    )
    dispatcher.include_router(create_agent_router(repo, agent))
    dispatcher.include_router(create_router(repo, dialogue, agent))
    inbox = Inbox(repo, bot, dispatcher, state)
    briefing = DailyBriefing(state.pool, mcp, agent.schedule, agent.knowledge)
    delivery = NotificationDelivery(OutboundQueue(state.pool, bot.id), bot, briefing)
    cleanup = asyncio.create_task(cleanup_history(traces, notifications))
    state.notifications = asyncio.create_task(delivery.run())
    state.polling_task = asyncio.create_task(poll(bot, inbox))
    state.worker = asyncio.create_task(inbox.run())
    stopping = asyncio.create_task(stop.wait())
    state.initialized = True
    try:
        done, _ = await asyncio.wait(
            [state.polling_task, state.worker, state.notifications, cleanup, stopping],
            return_when=asyncio.FIRST_COMPLETED,
        )
        for task in done:
            task.result()
    finally:
        state.initialized = False
        delivery.stop()
        inbox.stop()
        immediate = (state.polling_task, stopping, cleanup)
        for task in immediate:
            task.cancel()
        await asyncio.gather(*immediate, return_exceptions=True)
        # Both queues get their own grace period within the same Docker stop window.
        async with asyncio.TaskGroup() as draining:
            draining.create_task(drain(inbox, state.worker, DRAIN_SECONDS))
            draining.create_task(drain(delivery, state.notifications, STOP_TIMEOUT))


async def run(settings: Settings, stop=None):
    state = HealthState()
    bot = create_bot(settings)
    bot.session.middleware(state.polling)
    state.bot_id = bot.id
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
                runner = await start_health_server(state, settings.health_port)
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
        with suppress(NotImplementedError, RuntimeError):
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
            ClientDecodeError,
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
