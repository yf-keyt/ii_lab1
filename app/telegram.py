import asyncio
from dataclasses import dataclass
from time import monotonic

from aiogram import Bot
from aiogram.client.session.aiohttp import AiohttpSession
from aiogram.exceptions import TelegramNetworkError
from aiogram.methods import GetUpdates

from app.config import Settings

POLL_SERVER_TIMEOUT = 10
POLL_REQUEST_TIMEOUT = 20
POLL_HEALTH_GRACE = 5


@dataclass
class PollingMonitor:
    last_success_at: float | None = None

    @property
    def available(self) -> bool:
        return (
            self.last_success_at is not None
            and monotonic() - self.last_success_at <= POLL_REQUEST_TIMEOUT + POLL_HEALTH_GRACE
        )

    async def __call__(self, make_request, bot, method):
        if not isinstance(method, GetUpdates):
            return await make_request(bot, method)
        try:
            async with asyncio.timeout(POLL_REQUEST_TIMEOUT):
                result = await make_request(bot, method)
        except TimeoutError:
            self.last_success_at = None
            raise TelegramNetworkError(method, "getUpdates request timed out") from None
        except Exception:
            self.last_success_at = None
            raise
        self.last_success_at = monotonic()
        return result


def create_bot(settings: Settings) -> Bot:
    # Одна сессия для getMe, polling и ответов; прямого fallback нет.
    session = AiohttpSession(proxy=settings.telegram_proxy_url or None, timeout=40)
    return Bot(token=settings.bot_token, session=session)
