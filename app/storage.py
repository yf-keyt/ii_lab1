from contextlib import asynccontextmanager
from dataclasses import dataclass

import asyncpg

from app.config import Settings
from app.context import Turn, estimate_tokens
from app.llm import TEMPERATURES
from app.migrate import migrate
from app.prompts import PROMPTS


class BusyError(Exception):
    pass


@dataclass(frozen=True)
class Preferences:
    mode: str
    temperature: float
    translation_language: str | None = None


class UserSession:
    def __init__(self, connection: asyncpg.Connection, user_id: int, settings: Settings):
        self.connection = connection
        self.user_id = user_id
        self.settings = settings

    async def preferences(self) -> Preferences:
        row = await self.connection.fetchrow(
            "SELECT mode, temperature, translation_language FROM assistant_users WHERE user_id=$1",
            self.user_id,
        )
        return Preferences(row["mode"], float(row["temperature"]), row["translation_language"])

    async def history(self) -> list[Turn]:
        rows = await self.connection.fetch(
            "SELECT user_text, assistant_text FROM assistant_turns "
            "WHERE user_id=$1 ORDER BY id DESC LIMIT $2",
            self.user_id,
            self.settings.history_max_messages // 2,
        )
        return [Turn(row["user_text"], row["assistant_text"]) for row in reversed(rows)]

    async def reset(self) -> None:
        async with self.connection.transaction():
            await self.connection.execute(
                "UPDATE assistant_users SET translation_language=NULL WHERE user_id=$1",
                self.user_id,
            )
            await self.clear_turns()
            await self.connection.execute(
                "DELETE FROM notification_city_choices WHERE actor_id=$1", self.user_id
            )
            await self.connection.execute(
                "UPDATE pending_reminders SET state='cancelled' "
                "WHERE owner_id=$1 AND state='pending'",
                self.user_id,
            )

    async def clear_turns(self) -> None:
        await self.connection.execute(
            "UPDATE delivery_jobs SET state='done', payload=NULL, body=NULL "
            "WHERE owner_id=$1 AND state='failed'",
            self.user_id,
        )
        await self.connection.execute(
            "DELETE FROM agent_clarifications WHERE owner_id=$1", self.user_id
        )
        await self.connection.execute("DELETE FROM weather_choices WHERE owner_id=$1", self.user_id)
        await self.connection.execute("DELETE FROM assistant_turns WHERE user_id=$1", self.user_id)

    async def set_mode(self, mode: str) -> None:
        if mode not in PROMPTS:
            raise ValueError("Invalid mode")
        async with self.connection.transaction():
            changed = await self.connection.fetchval(
                "UPDATE assistant_users SET mode=$2 WHERE user_id=$1 AND mode<>$2 "
                "RETURNING user_id",
                self.user_id,
                mode,
            )
            if changed is not None:
                await self.clear_turns()

    async def set_temperature(self, temperature: float) -> None:
        if temperature not in TEMPERATURES:
            raise ValueError("Invalid temperature")
        await self.connection.execute(
            "UPDATE assistant_users SET temperature=$2 WHERE user_id=$1",
            self.user_id,
            temperature,
        )

    async def save_turn(self, text: str, answer: str, *, language: str | None = None) -> None:
        async with self.connection.transaction():
            if language is not None:
                previous = await self.connection.fetchval(
                    "SELECT translation_language FROM assistant_users WHERE user_id=$1 FOR UPDATE",
                    self.user_id,
                )
                if previous and previous.casefold() != language.casefold():
                    await self.clear_turns()
                await self.connection.execute(
                    "UPDATE assistant_users SET translation_language=$2 WHERE user_id=$1",
                    self.user_id,
                    language,
                )
            await self.connection.execute(
                "INSERT INTO assistant_turns (user_id, user_text, assistant_text) "
                "VALUES ($1, $2, $3)",
                self.user_id,
                text,
                answer,
            )
            rows = await self.connection.fetch(
                "SELECT id, user_text, assistant_text FROM assistant_turns "
                "WHERE user_id=$1 ORDER BY id DESC",
                self.user_id,
            )
            keep = []
            remaining = 512 * 1024  # independent storage budget per user, in UTF-8 bytes
            for row in rows:
                cost = estimate_tokens(row["user_text"]) + estimate_tokens(row["assistant_text"])
                if len(keep) * 2 + 2 > self.settings.history_max_messages or (
                    keep and cost > remaining
                ):
                    break
                keep.append(row["id"])
                remaining -= cost
            await self.connection.execute(
                "DELETE FROM assistant_turns WHERE user_id=$1 AND NOT (id=ANY($2::bigint[]))",
                self.user_id,
                keep,
            )


class Repository:
    def __init__(self, pool: asyncpg.Pool, settings: Settings):
        self.pool = pool
        self.settings = settings

    async def initialize(self) -> None:
        await migrate(self.pool)

    @asynccontextmanager
    async def session(self, user_id: int):
        if not 0 < user_id < 2**63:
            raise ValueError("Invalid user identifier")
        connection = await self.pool.acquire(timeout=5)
        try:
            # Session lock spans the LLM call without holding a SQL transaction.
            locked = await connection.fetchval("SELECT pg_try_advisory_lock($1)", user_id)
            if not locked:
                raise BusyError
            await connection.execute(
                "INSERT INTO assistant_users (user_id) VALUES ($1) ON CONFLICT DO NOTHING",
                user_id,
            )
            yield UserSession(connection, user_id, self.settings)
        finally:
            # asyncpg resets session locks on release, including cancellation/error paths.
            await self.pool.release(connection)
