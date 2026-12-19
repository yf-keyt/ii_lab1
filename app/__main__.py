import argparse
import asyncio
import logging

from aiogram import Dispatcher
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
from app.lifecycle import TaskTracker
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


async def cleanup_history(traces: TraceStore, notifications: Notifications) -> None:
    while True:
        for cleanup in (traces.prune_batches, notifications.prune_choices):
            try:
                await cleanup()
            except DB_ERRORS:
                logger.warning("history_cleanup_failed operation=%s", cleanup.__name__)
        await asyncio.sleep(PRUNE_INTERVAL)


async def run(settings: Settings) -> None:
    state = HealthState()
    bot = create_bot(settings)
    runner = None
    llm_session = None
    tracker = TaskTracker()
    trace_cleanup = None
    delivery = None
    delivery_task = None
    try:
        state.pool = await create_pool(settings)
        logger.info("PostgreSQL подключён: SELECT 1 выполнен.")
        # Начальная проверка токена и маршрута через прокси ограничена по времени.
        async with asyncio.timeout(30):
            me = await bot.get_me()
            webhook = await bot.get_webhook_info()
        if webhook.url:
            raise ConfigError(
                "У бота установлен webhook. Удалите его перед запуском polling "
                "или используйте отдельного учебного бота."
            )
        logger.info("Telegram доступен. Бот @%s запускает polling.", me.username)
        repository = Repository(state.pool, settings)
        await repository.initialize()
        llm_session = ClientSession()
        dialogue = Dialogue(LLMClient(settings, llm_session), settings)
        mcp = MCPTools(server_parameters(settings))
        try:
            await mcp.catalog()
        except DiscoveryError:
            pass
        reminders = ReminderActions(state.pool, settings.bot_token)
        traces = TraceStore(state.pool, settings.trace_retention_days)
        notifications = Notifications(state.pool, Weather(llm_session))
        agent = Agent(
            dialogue, mcp, reminders, supervisor=Supervisor(Router(dialogue.client)), traces=traces
        )
        dispatcher = Dispatcher()
        dispatcher.update.outer_middleware(tracker)
        dispatcher.update.outer_middleware(ObservePrivateDestination(notifications))
        dispatcher.include_router(create_trace_router(traces))
        dispatcher.include_router(create_notifications_router(notifications))
        dispatcher.include_router(
            create_reminder_router(
                reminders,
                ReminderMCPClient(reminder_server_parameters(settings)),
                state.pool,
            )
        )
        dispatcher.include_router(create_agent_router(repository, agent))
        dispatcher.include_router(create_router(repository, dialogue, agent))
        runner = await start_health_server(state, settings.health_port)
        trace_cleanup = asyncio.create_task(cleanup_history(traces, notifications))
        briefing = DailyBriefing(state.pool, mcp, agent.schedule, agent.knowledge)
        delivery = NotificationDelivery(OutboundQueue(state.pool, bot.id), bot, briefing)
        delivery_task = asyncio.create_task(delivery.run())
        state.polling_task = asyncio.create_task(
            dispatcher.start_polling(
                bot,
                db=state.pool,
                allowed_updates=dispatcher.resolve_used_update_types(),
                close_bot_session=False,
                tasks_concurrency_limit=settings.max_concurrent_updates,
            )
        )
        state.initialized = True
        completed, _ = await asyncio.wait(
            (state.polling_task, delivery_task), return_when=asyncio.FIRST_COMPLETED
        )
        for task in completed:
            task.result()
    finally:
        state.initialized = False
        if delivery is not None:
            delivery.stop()
        if state.polling_task and not state.polling_task.done():
            state.polling_task.cancel()
            await asyncio.gather(state.polling_task, return_exceptions=True)
        await tracker.close()
        if trace_cleanup:
            trace_cleanup.cancel()
            await asyncio.gather(trace_cleanup, return_exceptions=True)
        if delivery_task:
            done, _ = await asyncio.wait((delivery_task,), timeout=STOP_TIMEOUT)
            if not done:
                delivery_task.cancel()
            await asyncio.gather(delivery_task, return_exceptions=True)
        if runner:
            await runner.cleanup()
        await bot.session.close()
        if llm_session:
            await llm_session.close()
        if state.pool:
            try:
                async with asyncio.timeout(10):
                    await state.pool.close()
            except TimeoutError:
                state.pool.terminate()


def main() -> int:
    parser = argparse.ArgumentParser(description="AI-ассистент студента")
    parser.add_argument("--env-file", default=".env")
    args = parser.parse_args()
    try:
        settings = Settings.load(args.env_file)
    except ConfigError as exc:
        print(str(exc))
        return 1
    configure_logging(settings)
    try:
        asyncio.run(run(settings))
    except KeyboardInterrupt:
        logger.info("Бот остановлен.")
    except Exception as exc:
        logger.error(
            "Не удалось запустить бот (%s). Проверьте БД, токен и прокси.", type(exc).__name__
        )
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
