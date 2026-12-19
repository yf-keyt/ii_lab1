"""One durable, ordered update stream per private chat, including button callbacks."""

import asyncio
import logging

from aiogram import Bot, Dispatcher
from aiogram.exceptions import ClientDecodeError, TelegramAPIError, TelegramUnauthorizedError
from aiogram.methods import GetUpdates
from aiogram.types import CallbackQuery, Chat, Message, Update, User

from app.health import HealthState
from app.replies import ACTIVE, INSERT, Work, incoming
from app.storage import BusyError, Repository
from app.telegram import POLL_SERVER_TIMEOUT

logger = logging.getLogger(__name__)


async def poll(bot: Bot, inbox):
    offset = None
    delay = 1
    while True:
        try:
            batch = await bot(
                GetUpdates(
                    offset=offset,
                    timeout=POLL_SERVER_TIMEOUT,
                    allowed_updates=["message", "callback_query"],
                )
            )
        except TelegramUnauthorizedError:
            raise
        except (TelegramAPIError, ClientDecodeError, OSError) as exc:
            logger.warning("poll_error kind=%s", type(exc).__name__)
            await asyncio.sleep(max(delay, getattr(exc, "retry_after", 0)))
            delay = min(15, delay * 2)
            continue
        delay = 1
        if batch:
            # Advance only after an atomic insert of the entire Telegram batch.
            await inbox.ingest(batch)
            offset = batch[-1].update_id + 1


def restore(row):
    user = User(id=row["owner_id"], is_bot=False, first_name="User")
    message = Message(
        message_id=row["message_id"],
        date=row["message_date"] or row["created"],
        chat=Chat(id=row["chat_id"] or user.id, type="private"),
        from_user=user,
        text=None if row["callback_id"] else row["body"],
    )
    if row["callback_id"]:
        query = CallbackQuery(
            id=row["callback_id"],
            from_user=user,
            chat_instance="private",
            data=row["body"],
            message=message,
        )
        return Update(update_id=row["update_id"], callback_query=query)
    return Update(update_id=row["update_id"], message=message)


class Inbox:
    def __init__(self, repo: Repository, bot: Bot, dispatcher: Dispatcher, health: HealthState):
        self.repo, self.bot, self.dispatcher, self.health = repo, bot, dispatcher, health
        self.wake = asyncio.Event()
        self.stopping = False
        self.active = set()

    async def ingest(self, updates):
        rows = [args for update in updates if (args := incoming(self.bot.id, update))]
        if rows:
            async with self.repo.pool.acquire(timeout=5) as conn:
                await conn.executemany(INSERT, rows)
            self.wake.set()

    async def process(self, owner):
        async with self.repo.session(owner) as session:
            row = await session.connection.fetchrow(
                f"""SELECT *,due>now() AS deferred FROM delivery_jobs
                    WHERE bot_id=$1 AND owner_id=$2 AND {ACTIVE}
                    ORDER BY seq LIMIT 1""",
                self.bot.id,
                owner,
            )
            if not row or row["deferred"]:
                return
            work = Work(session, row, self.health)

            async def produce():
                return await self.dispatcher.feed_update(self.bot, restore(row), work=work)

            await work.run(self.bot, produce)

    async def _worker(self, owner):
        try:
            await self.process(owner)
        except BusyError:
            await asyncio.sleep(0.2)
        except Exception as exc:
            self.health.delivery.record("failed")
            logger.error("delivery_worker_failed kind=%s", type(exc).__name__)
            await asyncio.sleep(2)
        finally:
            self.active.discard(owner)
            self.wake.set()

    def stop(self):
        self.stopping = True
        self.wake.set()

    async def run(self):
        limit = self.repo.settings.max_concurrent_updates
        cleanup = 0
        async with asyncio.TaskGroup() as group:
            while not self.stopping:
                self.wake.clear()
                if len(self.active) < limit:
                    now = asyncio.get_running_loop().time()
                    if now >= cleanup:
                        await self.repo.pool.execute(
                            """UPDATE delivery_jobs SET state='done',payload=NULL
                               WHERE state='failed' AND created<now()-interval '24 hours';
                               DELETE FROM delivery_jobs WHERE state='done'
                               AND created<now()-interval '2 days'"""
                        )
                        cleanup = now + 3600
                    rows = await self.repo.pool.fetch(
                        f"""SELECT owner_id FROM (
                            SELECT DISTINCT ON(owner_id) owner_id,seq,due FROM delivery_jobs
                            WHERE bot_id=$1 AND {ACTIVE} AND owner_id<>ALL($2::bigint[])
                            ORDER BY owner_id,seq
                        ) q WHERE due<=now() ORDER BY seq LIMIT $3""",
                        self.bot.id,
                        list(self.active),
                        limit - len(self.active),
                    )
                    if self.stopping:
                        break
                    for row in rows:
                        owner = row["owner_id"]
                        self.active.add(owner)
                        group.create_task(self._worker(owner))
                try:
                    await asyncio.wait_for(self.wake.wait(), 1)
                except TimeoutError:
                    pass
