"""Durable private-text inbox. One ordered stream per (bot, owner)."""

import asyncio
import json
import logging
from dataclasses import asdict, dataclass
from datetime import UTC, datetime

import asyncpg
from aiogram import Bot, Dispatcher
from aiogram.types import Chat, Message, Update, User

from app.storage import BusyError, Repository, UserSession

logger = logging.getLogger(__name__)
ACTIVE = "state NOT IN ('done','failed')"
DAILY_COUNTS = """
SELECT count(*) FILTER(WHERE at_time>=date_trunc('day',$1::timestamptz,'UTC')),
       count(*) FILTER(WHERE at_time>$1::timestamptz-interval '60 seconds'),
       count(*) FILTER(WHERE owner=$2 AND at_time>=date_trunc('day',$1::timestamptz,'UTC')),
       count(*) FILTER(WHERE owner=$2 AND at_time>$1::timestamptz-interval '60 seconds')
FROM lab1_calls WHERE at_time>=$1::timestamptz-interval '1 day'
"""


class Limited(Exception):
    pass


@dataclass
class Reply:
    text: str
    source: str | None = None
    language: str | None = None
    markdown: bool = False
    truncated: bool = False
    notice: str | None = None


@dataclass
class Work:
    session: UserSession
    row: asyncpg.Record

    @property
    def db(self):
        return self.session.connection

    @property
    def seq(self):
        return self.row["seq"]

    async def reserve(self):
        cfg = self.session.settings
        async with self.db.transaction():
            # Lock only the check + reservation. Calls are charged even on timeout.
            await self.db.execute("SELECT pg_advisory_xact_lock(-901202)")
            now = await self.db.fetchval("SELECT clock_timestamp()")
            wait = await self.db.fetchval(
                "SELECT ceil(extract(epoch FROM until_time-$1::timestamptz))::int "
                "FROM lab1_cooldown WHERE until_time>$1",
                now,
            )
            if wait:
                raise Limited(f"Провайдер ограничил частоту. Повторите через {wait} с.")
            daily, minute, personal, burst = await self.db.fetchrow(
                DAILY_COUNTS, now, self.session.user_id
            )
            if daily >= cfg.daily_limit:
                raise Limited("Общий суточный лимит бота исчерпан до 00:00 UTC.")
            if personal >= cfg.user_daily_limit:
                raise Limited("Ваш суточный лимит исчерпан до 00:00 UTC.")
            if minute >= cfg.minute_limit or burst >= cfg.user_minute_limit:
                raise Limited("Слишком много запросов. Повторите через минуту.")
            await self.db.execute(
                "INSERT INTO lab1_calls(request,owner,at_time) VALUES($1,$2,$3)",
                self.seq,
                self.session.user_id,
                now,
            )
            await self.db.execute("UPDATE lab1_inbox SET state='generating' WHERE seq=$1", self.seq)

    async def cooldown(self, seconds):
        await self.db.execute(
            "INSERT INTO lab1_cooldown VALUES (1,now()+make_interval(secs=>$1)) "
            "ON CONFLICT(id) DO UPDATE SET "
            "until_time=greatest(lab1_cooldown.until_time,excluded.until_time)",
            seconds,
        )

    async def cache(self, reply):
        await self.db.execute(
            "UPDATE lab1_inbox SET state='ready',body=NULL,payload=$2::jsonb WHERE seq=$1",
            self.seq,
            json.dumps(asdict(reply)),
        )

    async def restore(self):
        # No implicit replay of an uncertain external call.
        if self.row["state"] == "generating":
            reply = Reply("Обработка прервалась. Отправьте вопрос заново. Автоповтора не было.")
            await self.cache(reply)
            return reply
        if self.row["state"] == "ready":
            return Reply(**json.loads(self.row["payload"]))
        return None

    async def retry(self):
        async with self.db.transaction():
            old = await self.db.fetchrow(
                "SELECT seq,payload,part FROM lab1_inbox WHERE bot=$1 AND owner=$2 "
                "AND state='failed' AND created>now()-interval '24 hours' "
                "ORDER BY seq DESC LIMIT 1 FOR UPDATE",
                self.row["bot"],
                self.session.user_id,
            )
            if not old:
                return Reply("Нет сохранённого ответа для повторной отправки.")
            await self.db.execute(
                "UPDATE lab1_inbox SET state='done',payload=NULL WHERE seq=$1", old["seq"]
            )
            self.row = await self.db.fetchrow(
                "UPDATE lab1_inbox SET state='ready',body=NULL,payload=$2,part=$3 "
                "WHERE seq=$1 RETURNING *",
                self.seq,
                old["payload"],
                old["part"],
            )
            return Reply(**json.loads(old["payload"]))

    async def sending(self):
        await self.db.execute("UPDATE lab1_inbox SET state='sending' WHERE seq=$1", self.seq)

    async def advance(self, part):
        await self.db.execute(
            "UPDATE lab1_inbox SET part=$2,state='ready',attempts=0 WHERE seq=$1", self.seq, part
        )

    async def defer(self, delay):
        await self.db.execute(
            "UPDATE lab1_inbox SET state='ready',attempts=attempts+1,"
            "due=now()+make_interval(secs=>$2) WHERE seq=$1",
            self.seq,
            delay,
        )

    async def failed(self):
        async with self.db.transaction():
            await self.forget_failed()
            await self.db.execute(
                "UPDATE lab1_inbox SET state='failed',body=NULL WHERE seq=$1", self.seq
            )

    async def forget_failed(self):
        await self.db.execute(
            "UPDATE lab1_inbox SET state='done',payload=NULL WHERE bot=$1 AND owner=$2 "
            "AND state='failed'",
            self.row["bot"],
            self.session.user_id,
        )

    async def finish(self, reply):
        async with self.db.transaction():
            if reply.source is not None:
                await self.forget_failed()
                await self.session.save_turn(reply.source, reply.text, language=reply.language)
            await self.db.execute(
                "UPDATE lab1_inbox SET state='done',payload=NULL,body=NULL WHERE seq=$1", self.seq
            )


class Inbox:
    def __init__(self, repo: Repository, bot: Bot, dispatcher: Dispatcher):
        self.repo, self.bot, self.dispatcher = repo, bot, dispatcher
        self.wake = asyncio.Event()
        self.active = set()
        self.stopping = False

    async def ingest(self, updates):
        rows = []
        for update in updates:
            m = update.message
            if (
                m
                and m.chat.type == "private"
                and m.text
                and m.from_user
                and not m.from_user.is_bot
                and m.chat.id == m.from_user.id
            ):
                rows.append((self.bot.id, update.update_id, m.from_user.id, m.message_id, m.text))
        if rows:
            async with self.repo.pool.acquire(timeout=5) as conn:
                await conn.executemany(
                    "INSERT INTO lab1_inbox(bot,update_id,owner,message_id,body) "
                    "VALUES($1,$2,$3,$4,$5) ON CONFLICT(bot,update_id) DO NOTHING",
                    rows,
                )
            self.wake.set()

    async def process(self, owner):
        async with self.repo.session(owner) as session:
            row = await session.connection.fetchrow(
                "SELECT *,due>now() AS deferred FROM lab1_inbox "
                f"WHERE bot=$1 AND owner=$2 AND {ACTIVE} "
                "ORDER BY seq LIMIT 1",
                self.bot.id,
                owner,
            )
            if not row or row["deferred"]:
                return
            work = Work(session, row)
            if row["state"] == "sending":
                # A crash during send leaves delivery indeterminate. Only /retry can resend it.
                await work.failed()
                return
            msg = Message(
                message_id=row["message_id"],
                date=datetime.now(UTC),
                chat=Chat(id=owner, type="private"),
                from_user=User(id=owner, is_bot=False, first_name="User"),
                text=row["body"] or "…",
            )
            await self.dispatcher.feed_update(
                self.bot, Update(update_id=row["update_id"], message=msg), work=work
            )

    async def _worker(self, owner):
        try:
            await self.process(owner)
        except BusyError:
            await asyncio.sleep(0.2)
        except Exception:
            logger.error("worker_failed")
            await asyncio.sleep(2)
        finally:
            self.active.discard(owner)
            self.wake.set()

    async def run(self):
        limit = self.repo.settings.max_concurrent_updates
        cleanup = 0
        async with asyncio.TaskGroup() as group:
            while not self.stopping:
                self.wake.clear()
                if len(self.active) < limit:
                    async with self.repo.pool.acquire(timeout=5) as conn:
                        now = asyncio.get_running_loop().time()
                        if now >= cleanup:
                            await conn.execute(
                                "UPDATE lab1_inbox SET state='done',payload=NULL "
                                "WHERE state='failed' AND created<now()-interval '24 hours'"
                            )
                            await conn.execute(
                                "DELETE FROM lab1_inbox WHERE state='done' "
                                "AND created<now()-interval '2 days' "
                                "AND NOT EXISTS (SELECT FROM lab1_calls WHERE request=seq "
                                "AND at_time>now()-interval '1 day')"
                            )
                            cleanup = now + 3600
                        owners = await conn.fetch(
                            "SELECT owner FROM (SELECT DISTINCT ON (owner) owner,seq,due "
                            "FROM lab1_inbox "
                            f"WHERE bot=$1 AND {ACTIVE} AND owner<>ALL($2::bigint[]) "
                            "ORDER BY owner,seq) q "
                            "WHERE due<=now() ORDER BY seq LIMIT $3",
                            self.bot.id,
                            list(self.active),
                            limit - len(self.active),
                        )
                    for row in owners:
                        owner = row["owner"]
                        self.active.add(owner)
                        group.create_task(self._worker(owner))
                try:
                    await asyncio.wait_for(self.wake.wait(), 1)
                except TimeoutError:
                    pass

    def stop(self):
        self.stopping = True
        self.wake.set()
