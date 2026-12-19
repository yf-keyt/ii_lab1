import asyncio
import logging

logger = logging.getLogger(__name__)


async def drain(inbox, worker, grace_seconds):
    """Stop claiming new work, then allow running deliveries to commit."""
    inbox.stop()
    try:
        async with asyncio.timeout(grace_seconds):
            await worker
    except TimeoutError:
        logger.warning("shutdown_drain_timeout")
