"""Persist the final Telegram chunks before sending. Never replay an uncertain call."""

from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from uuid import UUID

import asyncpg
from aiogram import Bot
from aiogram.exceptions import TelegramAPIError, TelegramRetryAfter
from aiogram.types import InlineKeyboardMarkup, Message, Update
from pydantic import BaseModel

from app.formatting import FormattedChunk, render_answer
from app.health import HealthState
from app.storage import UserSession


class Reply(BaseModel):
    parts: list[FormattedChunk]
    markup: InlineKeyboardMarkup | None = None
    source: str | None = None
    answer: str | None = None
    language: str | None = None
    confirmation: UUID | None = None
    weather_choice: UUID | None = None
    other_choice: UUID | None = None
    clarification: bool = False
    interrupted: bool = False

    @classmethod
    def text(
        cls,
        value: str,
        *,
        source=None,
        language=None,
        markdown=False,
        truncated=False,
        markup=None,
        confirmation=None,
        weather_choice=None,
        clarification=False,
        interrupted=False,
    ):
        parts = render_answer(value, markdown=markdown)
        if truncated:
            parts.append(
                FormattedChunk("Ответ достиг лимита генерации. Можно попросить продолжить.", [])
            )
        return cls(
            parts=parts,
            markup=markup,
            source=source,
            answer=value if source is not None else None,
            language=language,
            confirmation=confirmation,
            weather_choice=weather_choice,
            clarification=clarification,
            interrupted=interrupted,
        )

    async def send_part(self, bot: Bot, owner: int, index: int):
        part = self.parts[index]
        await bot.send_message(
            owner,
            part.text,
            entities=part.entities,
            parse_mode=None,
            reply_markup=self.markup if index == len(self.parts) - 1 else None,
        )

    async def commit_turn(self, session: UserSession):
        if self.source is not None:
            await session.save_turn(self.source, self.answer, language=self.language)


async def deliver_direct(handler, event, data):
    """Routers used without polling (e.g. isolated Dispatcher integration)."""
    result = await handler(event, data)
    if data.get("work") is None and isinstance(result, Reply):
        message = event if isinstance(event, Message) else event.message
        for index in range(len(result.parts)):
            await result.send_part(message.bot, message.chat.id, index)
    return result


INSERT = """
    INSERT INTO delivery_jobs
        (bot_id,update_id,owner_id,message_id,body,callback_id,message_date,chat_id)
    VALUES ($1,$2,$3,$4,$5,$6,$7,$8) ON CONFLICT(bot_id,update_id) DO NOTHING
"""
ACTIVE = "state NOT IN ('failed','done')"


def incoming(bot_id: int, update: Update):
    callback = update.callback_query
    message = callback.message if callback else update.message
    if not isinstance(message, Message) or message.chat.type != "private":
        return None
    user = callback.from_user if callback else message.from_user
    if not user or user.is_bot or message.chat.id != user.id:
        return None
    body = callback.data if callback else message.text
    if not body or "\x00" in body or (callback and not body.startswith(("remind:", "weather:"))):
        return None
    return (
        bot_id,
        update.update_id,
        user.id,
        message.message_id,
        body,
        callback.id if callback else None,
        message.date,
        message.chat.id,
    )


@dataclass
class Work:
    session: UserSession
    row: asyncpg.Record
    health: HealthState | None = None

    @property
    def db(self):
        return self.session.connection

    @property
    def seq(self):
        return self.row["seq"]

    @property
    def origin(self):
        old = self.row["original_update"]
        return old if old is not None else self.row["update_id"]

    async def current(self, reply):
        actor = (self.row["bot_id"], self.session.user_id)
        if reply.confirmation:
            return await self.db.fetchval(
                """SELECT EXISTS (SELECT FROM pending_reminders
                   WHERE bot_id=$1 AND owner_id=$2 AND id=$3 AND state='pending'
                   AND expires_at>clock_timestamp() AND remind_at>clock_timestamp())""",
                *actor,
                reply.confirmation,
            )
        if reply.weather_choice:
            choices = [x for x in (reply.weather_choice, reply.other_choice) if x]
            count = await self.db.fetchval(
                """SELECT count(*) FROM weather_choices
                   WHERE bot_id=$1 AND owner_id=$2 AND id=ANY($3::uuid[])
                     AND expires_at>clock_timestamp()""",
                *actor,
                choices,
            )
            return count == len(choices)
        if reply.clarification:
            return await self.db.fetchval(
                """SELECT EXISTS (SELECT FROM agent_clarifications
                   WHERE bot_id=$1 AND owner_id=$2 AND update_id=$3
                     AND expires_at>clock_timestamp())""",
                *actor,
                self.origin,
            )
        return reply.markup is None

    @classmethod
    async def direct(cls, session, bot, update):
        args = incoming(bot.id, update)
        if args is None:
            return None
        await session.connection.execute(INSERT, *args)
        row = await session.connection.fetchrow(
            f"""SELECT * FROM delivery_jobs WHERE bot_id=$1 AND owner_id=$2
                AND update_id=$3 AND {ACTIVE} AND due<=now()""",
            bot.id,
            session.user_id,
            update.update_id,
        )
        return cls(session, row) if row else None

    async def audit(self, status):
        await self.db.execute(
            """UPDATE agent_decisions SET delivery=$4
               WHERE bot_id=$1 AND owner_id=$2 AND update_id=$3""",
            self.row["bot_id"],
            self.session.user_id,
            self.origin,
            status,
        )

    async def retry(self):
        async with self.db.transaction():
            old = await self.db.fetchrow(
                """SELECT * FROM delivery_jobs WHERE bot_id=$1 AND owner_id=$2
                   AND state='failed' AND created>now()-interval '24 hours'
                   ORDER BY seq DESC LIMIT 1 FOR UPDATE""",
                self.row["bot_id"],
                self.session.user_id,
            )
            if old is None:
                return Reply.text("Нет сохранённого ответа для повторной отправки.")
            self.row = await self.db.fetchrow(
                """UPDATE delivery_jobs SET state='ready',payload=$2,part=$3,
                   original_update=$4,created=$5 WHERE seq=$1 RETURNING *""",
                self.seq,
                old["payload"],
                old["part"],
                old["original_update"] if old["original_update"] is not None else old["update_id"],
                old["created"],
            )
            await self.db.execute(
                "UPDATE delivery_jobs SET state='done',payload=NULL WHERE seq=$1", old["seq"]
            )
            return Reply.model_validate_json(old["payload"])

    async def failed(self):
        async with self.db.transaction():
            await self.db.execute("UPDATE delivery_jobs SET state='failed' WHERE seq=$1", self.seq)
            await self.audit("failed")
        if self.health:
            self.health.delivery.record("failed")
            if self.row["payload"] and Reply.model_validate_json(self.row["payload"]).source:
                self.health.answer.record("failed")

    async def deliver(self, bot: Bot, reply: Reply):
        for index in range(self.row["part"], len(reply.parts)):
            await self.db.execute("UPDATE delivery_jobs SET state='sending' WHERE seq=$1", self.seq)
            try:
                await reply.send_part(bot, self.session.user_id, index)
            except (TelegramAPIError, OSError, TimeoutError) as exc:
                if self.health:
                    self.health.delivery.record("failed")
                    if reply.source is not None:
                        self.health.answer.record("failed")
                # A definite negative acknowledgement is safe to retry. Network loss is not.
                if (
                    isinstance(exc, TelegramRetryAfter)
                    and 0 < exc.retry_after <= 60
                    and self.row["attempts"] < 2
                ):
                    await self.db.execute(
                        """UPDATE delivery_jobs SET state='ready',attempts=attempts+1,
                           due=now()+make_interval(secs=>$2) WHERE seq=$1""",
                        self.seq,
                        exc.retry_after,
                    )
                else:
                    await self.failed()
                return
            await self.db.execute(
                "UPDATE delivery_jobs SET state='ready',part=$2,attempts=0 WHERE seq=$1",
                self.seq,
                index + 1,
            )
        async with self.db.transaction():
            if reply.source is not None:
                await self.db.execute(
                    """UPDATE delivery_jobs SET state='done',payload=NULL
                       WHERE bot_id=$1 AND owner_id=$2 AND state='failed'""",
                    self.row["bot_id"],
                    self.session.user_id,
                )
                await reply.commit_turn(self.session)
            await self.db.execute(
                "UPDATE delivery_jobs SET state='done',payload=NULL WHERE seq=$1", self.seq
            )
            await self.audit("interrupted" if reply.interrupted else "sent")
        if self.health:
            self.health.delivery.record("ok")
            if reply.source is not None:
                self.health.answer.record("ok")

    async def run(self, bot: Bot, produce: Callable[[], Awaitable[Reply]]):
        state = self.row["state"]
        if state == "sending":
            # A process death between HTTP acceptance and recording the part.
            await self.failed()
            return
        if state == "ready":
            reply = Reply.model_validate_json(self.row["payload"])
        else:
            if state == "working":
                reply = Reply.text(
                    "Обработка прервалась. Проверьте /why. Автоповтора не было.", interrupted=True
                )
            else:
                await self.db.execute(
                    """UPDATE delivery_jobs SET state='working',body=NULL,callback_id=NULL
                       WHERE seq=$1""",
                    self.seq,
                )
                reply = await produce()
                if not isinstance(reply, Reply):
                    reply = Reply.text("Не удалось обработать сообщение.")
        # A retry may happen after a newer action replaced the original card.
        # Never change an already acknowledged reply waiting for the history commit.
        save = self.row["state"] != "ready"
        if self.row["part"] == 0 and not await self.current(reply):
            reply = Reply.text("Ответ устарел. Повторите исходный запрос.", interrupted=True)
            save = True
        if save:
            await self.db.execute(
                "UPDATE delivery_jobs SET state='ready',payload=$2::jsonb WHERE seq=$1",
                self.seq,
                reply.model_dump_json(exclude_none=True),
            )
        await self.deliver(bot, reply)
