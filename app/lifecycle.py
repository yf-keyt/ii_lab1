import asyncio
import logging

from aiogram import BaseMiddleware


class TaskTracker(BaseMiddleware):
    """Cancel handlers before closing their HTTP sessions and database pool."""

    def __init__(self):
        self.tasks = set()
        self.stopping = False

    async def __call__(self, handler, event, data):
        if self.stopping:
            return None
        task = asyncio.current_task()
        self.tasks.add(task)
        try:
            return await handler(event, data)
        finally:
            self.tasks.discard(task)

    async def close(self):
        self.stopping = True
        tasks = tuple(self.tasks)
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)


logger = logging.getLogger(__name__)


async def drain(inbox, worker, grace_seconds):
    """Stop claiming new work, then allow running deliveries to commit."""
    inbox.stop()
    try:
        async with asyncio.timeout(grace_seconds):
            await worker
    except TimeoutError:
        logger.warning("shutdown_drain_timeout")
