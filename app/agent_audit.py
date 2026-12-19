"""Краткий аудит без сообщений пользователя и необработанных аргументов."""

from dataclasses import dataclass
from datetime import datetime
from uuid import UUID, uuid4

import asyncpg


@dataclass(frozen=True)
class Decision:
    action: str
    tools: tuple[str, ...] = ()
    arguments: str = ""
    verification: str = "not_required"
    outcome: str = "ok"
    reason: str = "ordinary"


@dataclass(frozen=True)
class RequestOwner:
    bot: int
    user: int
    update: int


async def save_decision(
    connection: asyncpg.Connection | asyncpg.Pool,
    owner: RequestOwner,
    started: datetime,
    elapsed_ms: int,
    decision: Decision,
) -> None:
    await connection.execute(
        """
        INSERT INTO agent_decisions
            (bot_id, owner_id, observed_at, duration_ms, update_id, delivery, action, tools,
             arguments, verification, outcome, reason)
        VALUES ($1,$2,$3,$4,$5,'pending',$6,$7,$8,$9,$10,$11)
        """,
        owner.bot,
        owner.user,
        started,
        elapsed_ms,
        owner.update,
        decision.action,
        list(decision.tools),
        decision.arguments,
        decision.verification,
        decision.outcome,
        decision.reason,
    )


async def last_decision(pool: asyncpg.Pool, bot: int, owner: int) -> asyncpg.Record | None:
    return await pool.fetchrow(
        """
        SELECT d.observed_at, d.action, d.tools, d.arguments, d.verification, d.outcome,
               d.reason, d.delivery, u.timezone
        FROM agent_decisions d JOIN assistant_users u ON u.user_id = d.owner_id
        WHERE d.bot_id = $1 AND d.owner_id = $2 ORDER BY d.id DESC LIMIT 1
        """,
        bot,
        owner,
    )


async def save_weather_choice(
    connection: asyncpg.Connection, owner: RequestOwner, city: str, locations: list[int]
) -> UUID:
    identifier = uuid4()
    await connection.execute(
        """
        INSERT INTO weather_choices (id, bot_id, owner_id, city, location_ids, expires_at)
        VALUES ($1,$2,$3,$4,$5, clock_timestamp() + interval '5 minutes')
        ON CONFLICT (bot_id, owner_id) DO UPDATE SET
          id = EXCLUDED.id, city = EXCLUDED.city, location_ids = EXCLUDED.location_ids,
          expires_at = EXCLUDED.expires_at
        """,
        identifier,
        owner.bot,
        owner.user,
        city,
        locations,
    )
    return identifier


async def consume_weather_choice(
    connection: asyncpg.Connection, owner: RequestOwner, identifier: UUID, index: int
) -> tuple[str, int] | None:
    row = await connection.fetchrow(
        """
        DELETE FROM weather_choices
        WHERE id = $1 AND bot_id = $2 AND owner_id = $3 AND expires_at > clock_timestamp()
          AND $4::integer BETWEEN 1 AND cardinality(location_ids)
        RETURNING city, location_ids[$4::integer] AS location
        """,
        identifier,
        owner.bot,
        owner.user,
        index,
    )
    return (row["city"], row["location"]) if row is not None else None
