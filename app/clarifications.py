"""Private, expiring follow-up context. It never grants permission to write."""

from dataclasses import dataclass
from datetime import datetime

import asyncpg

from app.agent_audit import RequestOwner
from app.tool_contracts import ToolDataError


@dataclass(frozen=True)
class FollowUp:
    update: int
    request: str
    question: str
    reference_at: datetime


@dataclass(frozen=True)
class RoutingState:
    zone: str | None
    revision: int
    pending: FollowUp | None = None

    async def verify_locked(self, conn: asyncpg.Connection, bot: int, user: int) -> None:
        # The caller locks assistant_users first, in the same order as zone changes.
        row = await conn.fetchrow(
            "SELECT timezone, timezone_revision FROM assistant_users WHERE user_id=$1 FOR UPDATE",
            user,
        )
        if (row["timezone"], row["timezone_revision"]) != (self.zone, self.revision):
            raise ToolDataError("timezone_changed")
        if self.pending and not await conn.fetchval(
            """SELECT true FROM agent_clarifications
               WHERE bot_id=$1 AND owner_id=$2 AND update_id=$3
                 AND expires_at > clock_timestamp() FOR UPDATE""",
            bot,
            user,
            self.pending.update,
        ):
            raise ToolDataError("clarification_expired")


async def routing_state(conn: asyncpg.Connection, owner: RequestOwner) -> RoutingState:
    row = await conn.fetchrow(
        """WITH expired AS (
               DELETE FROM agent_clarifications
               WHERE bot_id=$1 AND owner_id=$2 AND expires_at <= statement_timestamp()
           )
           SELECT u.timezone, u.timezone_revision, c.update_id, c.request, c.question,
                  c.reference_at
           FROM assistant_users u LEFT JOIN agent_clarifications c
             ON c.owner_id=u.user_id AND c.bot_id=$1 AND c.update_id<>$3
               AND c.expires_at > statement_timestamp() AND c.reference_at IS NOT NULL
           WHERE u.user_id=$2""",
        owner.bot,
        owner.user,
        owner.update,
    )
    pending = None
    if row["update_id"] is not None:
        pending = FollowUp(row["update_id"], row["request"], row["question"], row["reference_at"])
    return RoutingState(row["timezone"], row["timezone_revision"], pending)


async def ask_again(
    conn: asyncpg.Connection,
    owner: RequestOwner,
    state: RoutingState,
    request: str,
    question: str,
    reference_at: datetime,
) -> None:
    async with conn.transaction():
        await state.verify_locked(conn, owner.bot, owner.user)
        await conn.execute(
            """INSERT INTO agent_clarifications
                 (bot_id,owner_id,update_id,request,question,reference_at,expires_at)
               VALUES ($1,$2,$3,$4,$5,$6,clock_timestamp()+interval '5 minutes')
               ON CONFLICT (bot_id,owner_id) DO UPDATE SET
                 reference_at=EXCLUDED.reference_at,
                 update_id=EXCLUDED.update_id, request=EXCLUDED.request, question=EXCLUDED.question,
                 expires_at=CASE WHEN $7 THEN agent_clarifications.expires_at
                                 ELSE EXCLUDED.expires_at END
                 WHERE agent_clarifications.update_id<>EXCLUDED.update_id""",
            owner.bot,
            owner.user,
            owner.update,
            request,
            question,
            reference_at,
            state.pending is not None,
        )


async def forget(conn: asyncpg.Connection, owner: RequestOwner, prior: FollowUp) -> None:
    await conn.execute(
        "DELETE FROM agent_clarifications WHERE bot_id=$1 AND owner_id=$2 AND update_id=$3",
        owner.bot,
        owner.user,
        prior.update,
    )
