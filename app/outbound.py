"""Транзакционные переходы очереди исходящих уведомлений."""

from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Literal
from uuid import UUID, uuid4

import asyncpg

LATE_WINDOW = timedelta(minutes=15)
LEASE_TIME = timedelta(seconds=30)
SEND_TIMEOUT = 8
MAX_ATTEMPTS = 3
BATCH_SIZE = 64
Outcome = Literal["sent", "retryable", "permanent", "unknown", "skipped"]
Code = Literal[
    "deadline",
    "confirmation_lost",
    "destination_unavailable",
    "lease_expired",
    "rate_limit",
    "telegram_server",
    "telegram_rejected",
    "network_unknown",
    "timeout_unknown",
    "reply_unknown",
    "invalid_reminder",
]


@dataclass(frozen=True)
class Lease:
    event_id: UUID
    owner: UUID
    token: UUID
    number: int


@dataclass(frozen=True)
class Dispatch:
    chat_id: int
    text: str
    timezone: str
    due_at: datetime
    late: bool
    lease_budget_seconds: float


@dataclass(frozen=True)
class DeliveryResult:
    outcome: Outcome
    code: Code | None = None
    message_id: int | None = None
    retry_after: int = 0


class OutboundQueue:
    def __init__(
        self, pool: asyncpg.Pool, bot_id: int, *, clock: Callable[[], datetime] | None = None
    ):
        self.pool = pool
        self.bot_id = bot_id
        self.clock = clock

    async def _now(self, conn: asyncpg.Connection) -> datetime:
        if self.clock is not None:
            return self.clock()
        return await conn.fetchval("SELECT clock_timestamp()")

    async def enqueue(self) -> int:
        async with self.pool.acquire() as conn:
            now = await self._now(conn)
            return await conn.fetchval(
                """
                WITH candidates AS (
                    SELECT r.id, r.owner_id, r.remind_at, r.remind_at + $3::interval AS deadline
                    FROM reminders r JOIN pending_reminders p
                        ON r.action_id = p.id AND r.owner_id = p.owner_id
                    WHERE p.bot_id = $1 AND p.state = 'completed'
                        AND NOT EXISTS (
                            SELECT 1 FROM outbound_events e
                            WHERE e.kind = 'reminder' AND e.reminder_id = r.id
                        )
                    ORDER BY r.remind_at + $3::interval < $2, r.remind_at, r.id LIMIT $4
                ), inserted AS (
                    INSERT INTO outbound_events
                        (kind, reminder_id, bot_id, actor_id, due_at, deadline_at, next_attempt_at,
                         status, error_code)
                    SELECT 'reminder', id, $1, owner_id, remind_at, deadline, remind_at,
                        CASE WHEN deadline < $2 THEN 'missed' ELSE 'pending' END,
                        CASE WHEN deadline < $2 THEN 'deadline' END
                    FROM candidates
                    ON CONFLICT (kind, reminder_id) DO NOTHING
                    RETURNING id
                )
                SELECT count(*) FROM inserted
                """,
                self.bot_id,
                now,
                LATE_WINDOW,
                BATCH_SIZE,
            )

    async def claim(self, owner: UUID) -> Lease | None:
        async with self.pool.acquire() as conn, conn.transaction():
            now = await self._now(conn)
            token = uuid4()
            row = await conn.fetchrow(
                """
                WITH candidate AS (
                    SELECT id FROM outbound_events e
                    WHERE bot_id = $1 AND status IN ('pending', 'retry_wait')
                        AND due_at <= $2 AND next_attempt_at <= $2 AND deadline_at >= $2
                        AND attempts < $3
                        AND EXISTS (
                            SELECT 1 FROM notification_preferences n
                            WHERE n.bot_id = e.bot_id AND n.actor_id = e.actor_id
                        )
                    ORDER BY next_attempt_at, due_at, id LIMIT 1 FOR UPDATE SKIP LOCKED
                )
                UPDATE outbound_events e
                SET status = 'sending', attempts = attempts + 1, lease_owner = $4,
                    lease_token = $5, lease_until = $2 + $6::interval
                FROM candidate WHERE e.id = candidate.id
                RETURNING e.id, e.attempts
                """,
                self.bot_id,
                now,
                MAX_ATTEMPTS,
                owner,
                token,
                LEASE_TIME,
            )
            if row is None:
                return None
            await conn.execute(
                """
                INSERT INTO outbound_attempts (event_id, number, token, claimed_at, outcome)
                VALUES ($1, $2, $3, $4, 'leased')
                """,
                row["id"],
                row["attempts"],
                token,
                now,
            )
            return Lease(row["id"], owner, token, row["attempts"])

    async def _locked(self, conn: asyncpg.Connection, lease: Lease) -> asyncpg.Record | None:
        return await conn.fetchrow(
            """
            SELECT e.*, a.outcome AS attempt_outcome
            FROM outbound_events e JOIN outbound_attempts a
                ON a.event_id = e.id AND a.number = e.attempts AND a.token = e.lease_token
            WHERE e.id = $1 AND e.bot_id = $2 AND e.status = 'sending'
                AND e.lease_owner = $3 AND e.lease_token = $4 AND e.attempts = $5
            FOR UPDATE OF e
            """,
            lease.event_id,
            self.bot_id,
            lease.owner,
            lease.token,
            lease.number,
        )

    async def authorize(self, lease: Lease) -> Dispatch | None:
        async with self.pool.acquire() as conn, conn.transaction():
            row = await self._locked(conn, lease)
            if row is None or row["attempt_outcome"] != "leased":
                return None
            reminder = await conn.fetchrow(
                """
                SELECT r.text, r.timezone FROM reminders r JOIN pending_reminders p
                    ON r.action_id = p.id AND r.owner_id = p.owner_id
                WHERE r.id = $1 AND p.bot_id = $2 AND r.owner_id = $3 AND p.state = 'completed'
                """,
                row["reminder_id"],
                self.bot_id,
                row["actor_id"],
            )
            chat_id = await conn.fetchval(
                """
                SELECT destination_chat_id FROM notification_preferences
                WHERE bot_id = $1 AND actor_id = $2 FOR SHARE
                """,
                self.bot_id,
                row["actor_id"],
            )
            now = await self._now(conn)
            if row["lease_until"] <= now:
                return None
            if now > row["deadline_at"]:
                await self._close(conn, row, now, DeliveryResult("skipped", "deadline"))
                return None
            if reminder is None:
                await self._close(conn, row, now, DeliveryResult("skipped", "confirmation_lost"))
                return None
            if chat_id is None:
                await self._close(
                    conn, row, now, DeliveryResult("skipped", "destination_unavailable")
                )
                return None
            if row["lease_until"] <= now + timedelta(seconds=SEND_TIMEOUT):
                return None
            await conn.execute(
                """
                UPDATE outbound_attempts SET send_started_at = $3, outcome = 'sending'
                WHERE event_id = $1 AND number = $2
                """,
                row["id"],
                row["attempts"],
                now,
            )
            return Dispatch(
                chat_id,
                reminder["text"],
                reminder["timezone"],
                row["due_at"],
                now > row["due_at"],
                (row["lease_until"] - now).total_seconds() - SEND_TIMEOUT,
            )

    async def finish(self, lease: Lease, result: DeliveryResult) -> bool:
        async with self.pool.acquire() as conn, conn.transaction():
            row = await self._locked(conn, lease)
            if row is None or row["attempt_outcome"] != "sending":
                return False
            now = await self._now(conn)
            if row["lease_until"] <= now:
                return False
            await self._close(conn, row, now, result)
            return True

    async def recover(self) -> int:
        async with self.pool.acquire() as conn, conn.transaction():
            now = await self._now(conn)
            rows = await conn.fetch(
                """
                SELECT e.*, a.outcome AS attempt_outcome
                FROM outbound_events e JOIN outbound_attempts a
                    ON a.event_id = e.id AND a.number = e.attempts AND a.token = e.lease_token
                WHERE e.bot_id = $1 AND e.status = 'sending' AND e.lease_until <= $2
                ORDER BY e.lease_until, e.id LIMIT $3 FOR UPDATE OF e SKIP LOCKED
                """,
                self.bot_id,
                now,
                BATCH_SIZE,
            )
            for row in rows:
                outcome = "unknown" if row["attempt_outcome"] == "sending" else "skipped"
                await self._close(conn, row, now, DeliveryResult(outcome, "lease_expired"))
            expired = await conn.fetchval(
                """
                WITH stale AS (
                    SELECT id FROM outbound_events
                    WHERE bot_id = $1 AND status IN ('pending', 'retry_wait') AND deadline_at < $2
                    ORDER BY deadline_at, id LIMIT $3 FOR UPDATE SKIP LOCKED
                ), updated AS (
                    UPDATE outbound_events e SET status = 'missed', error_code = 'deadline'
                    FROM stale WHERE e.id = stale.id RETURNING e.id
                )
                SELECT count(*) FROM updated
                """,
                self.bot_id,
                now,
                BATCH_SIZE,
            )
            return len(rows) + expired

    @staticmethod
    async def _close(
        conn: asyncpg.Connection, row: asyncpg.Record, now: datetime, result: DeliveryResult
    ) -> None:
        status, next_at, code = next_state(row, now, result)
        await conn.execute(
            """
            UPDATE outbound_attempts SET outcome = $3, finished_at = $4, error_code = $5
            WHERE event_id = $1 AND number = $2
            """,
            row["id"],
            row["attempts"],
            result.outcome,
            now,
            result.code,
        )
        await conn.execute(
            """
            UPDATE outbound_events
            SET status = $2, next_attempt_at = $3, error_code = $4, lease_owner = NULL,
                lease_token = NULL, lease_until = NULL, sent_at = $5, telegram_message_id = $6
            WHERE id = $1
            """,
            row["id"],
            status,
            next_at,
            code,
            now if status == "sent" else None,
            result.message_id,
        )


def next_state(
    row: asyncpg.Record, now: datetime, result: DeliveryResult
) -> tuple[str, datetime, Code | None]:
    previous_due = row["next_attempt_at"]
    if result.outcome == "sent":
        return "sent", previous_due, None
    if result.code == "confirmation_lost":
        return "cancelled", previous_due, result.code
    if result.outcome == "permanent":
        return "failed", previous_due, result.code
    if row["deadline_at"] < now:
        return "missed", previous_due, "deadline"
    if row["attempts"] >= MAX_ATTEMPTS:
        return "failed", previous_due, result.code
    delay = max(15 if row["attempts"] == 1 else 60, result.retry_after)
    if delay > (row["deadline_at"] - now).total_seconds():
        return "missed", previous_due, "deadline"
    return "retry_wait", now + timedelta(seconds=delay), result.code
