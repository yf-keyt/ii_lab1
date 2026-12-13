"""Транзакционные переходы очереди исходящих уведомлений."""

from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Literal
from uuid import UUID, uuid4

import asyncpg

from app.briefing_time import BriefingWindow, briefing_window
from app.reminder_time import zone_for
from app.tool_contracts import ToolDataError
from app.weather import ConfirmedPlace

LATE_WINDOW = timedelta(minutes=15)
LEASE_TIME = timedelta(seconds=30)
SEND_TIMEOUT = 8
MAX_ATTEMPTS = 3
BATCH_SIZE = 64
Outcome = Literal["sent", "retryable", "permanent", "unknown", "skipped"]
Kind = Literal["reminder", "briefing"]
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
    "briefing_revoked",
    "briefing_changed",
]


@dataclass(frozen=True)
class Lease:
    event_id: UUID
    owner: UUID
    token: UUID
    number: int
    kind: Kind = "reminder"


@dataclass(frozen=True)
class Dispatch:
    chat_id: int
    text: str
    timezone: str
    due_at: datetime
    late: bool
    lease_budget_seconds: float
    kind: Kind = "reminder"


@dataclass(frozen=True)
class BriefingSeed:
    bot_id: int
    actor_id: int
    place: ConfirmedPlace
    window: BriefingWindow
    prepared_at: datetime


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

    async def enqueue_briefings(self) -> int:
        async with self.pool.acquire() as conn:
            now = await self._now(conn)
            timezones = await conn.fetch(
                """
                SELECT DISTINCT u.timezone FROM notification_preferences n
                JOIN assistant_users u ON u.user_id = n.actor_id
                WHERE n.bot_id = $1 AND n.briefing_enabled_at IS NOT NULL AND u.timezone IS NOT NULL
                """,
                self.bot_id,
            )
            windows = []
            for entry in timezones:
                timezone = entry["timezone"]
                try:
                    today = now.astimezone(zone_for(timezone)).date()
                    window = briefing_window(today, timezone)
                except ToolDataError:
                    continue
                if window and window.due <= now <= window.deadline:
                    windows.append(window)
            if not windows:
                return 0
            return await conn.fetchval(
                """
                WITH windows AS (
                    SELECT * FROM unnest(
                        $3::text[], $4::date[], $5::timestamptz[], $6::timestamptz[]
                    ) w(zone, day, due, deadline)
                ), candidates AS (
                    SELECT n.actor_id, n.briefing_revision, w.*
                    FROM notification_preferences n
                    JOIN assistant_users u ON u.user_id = n.actor_id
                    JOIN windows w ON w.zone = u.timezone
                    LEFT JOIN outbound_events e ON e.kind = 'briefing' AND e.bot_id = n.bot_id
                        AND e.actor_id = n.actor_id AND e.local_date = w.day
                    WHERE n.bot_id = $1 AND n.briefing_enabled_at <= $2 AND (
                        e.id IS NULL OR (e.attempts = 0 AND (
                            e.status = 'cancelled' OR (e.status = 'pending'
                                AND (e.briefing_timezone, e.briefing_revision) IS DISTINCT FROM
                                    (w.zone, n.briefing_revision))
                        ))
                    )
                    ORDER BY w.due, n.actor_id LIMIT $7
                ), inserted AS (
                    INSERT INTO outbound_events AS e
                        (kind, bot_id, actor_id, due_at, deadline_at, next_attempt_at, status,
                         local_date, briefing_timezone, briefing_revision)
                    SELECT 'briefing', $1, actor_id, due, deadline, due, 'pending', day, zone,
                        briefing_revision FROM candidates
                    ON CONFLICT (kind, bot_id, actor_id, local_date) DO UPDATE SET
                        due_at = excluded.due_at, deadline_at = excluded.deadline_at,
                        next_attempt_at = excluded.due_at,
                        briefing_timezone = excluded.briefing_timezone,
                        briefing_revision = excluded.briefing_revision,
                        status = 'pending', error_code = NULL
                    WHERE e.attempts = 0 AND e.briefing_revision <= excluded.briefing_revision
                        AND (e.status = 'cancelled' OR (e.status = 'pending'
                            AND (e.briefing_timezone, e.briefing_revision) IS DISTINCT FROM
                                (excluded.briefing_timezone, excluded.briefing_revision)))
                    RETURNING id
                )
                SELECT count(*) FROM inserted
                """,
                self.bot_id,
                now,
                [window.timezone for window in windows],
                [window.date for window in windows],
                [window.due for window in windows],
                [window.deadline for window in windows],
                BATCH_SIZE,
            )

    async def cancel_stale_briefings(self) -> int:
        return await self.pool.fetchval(
            """
            WITH stale AS (
                SELECT e.id FROM outbound_events e
                WHERE e.bot_id = $1 AND e.kind = 'briefing'
                    AND e.status IN ('pending', 'retry_wait')
                    AND NOT EXISTS (
                        SELECT 1 FROM notification_preferences n JOIN assistant_users u
                            ON u.user_id = n.actor_id
                        WHERE n.bot_id = e.bot_id AND n.actor_id = e.actor_id
                            AND n.briefing_enabled_at IS NOT NULL
                            AND n.briefing_revision = e.briefing_revision
                            AND u.timezone = e.briefing_timezone
                    )
                ORDER BY e.id LIMIT $2 FOR UPDATE OF e SKIP LOCKED
            ), cancelled AS (
                UPDATE outbound_events e SET status = 'cancelled', error_code = 'briefing_changed'
                FROM stale WHERE e.id = stale.id RETURNING e.id
            )
            SELECT count(*) FROM cancelled
            """,
            self.bot_id,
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
                RETURNING e.id, e.attempts, e.kind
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
            return Lease(row["id"], owner, token, row["attempts"], row["kind"])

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
            if row is None or row["kind"] != "reminder" or row["attempt_outcome"] != "leased":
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
            await self._begin_send(conn, row, now)
            return Dispatch(
                chat_id,
                reminder["text"],
                reminder["timezone"],
                row["due_at"],
                now > row["due_at"],
                (row["lease_until"] - now).total_seconds() - SEND_TIMEOUT,
            )

    async def _briefing(
        self, conn: asyncpg.Connection, row: asyncpg.Record
    ) -> tuple[BriefingSeed, int] | None:
        if row["kind"] != "briefing" or row["attempt_outcome"] != "leased":
            return None
        timezone = await conn.fetchval(
            "SELECT timezone FROM assistant_users WHERE user_id = $1 FOR SHARE", row["actor_id"]
        )
        prefs = await conn.fetchrow(
            """
            SELECT destination_chat_id, city_id, city_label, latitude, longitude,
                briefing_enabled_at, briefing_revision FROM notification_preferences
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
        if prefs is None or prefs["briefing_enabled_at"] is None:
            await self._close(conn, row, now, DeliveryResult("skipped", "briefing_revoked"))
            return None
        if (
            prefs["briefing_revision"] != row["briefing_revision"]
            or timezone != row["briefing_timezone"]
            or prefs["city_id"] is None
            or prefs["briefing_enabled_at"] > now
        ):
            await self._close(conn, row, now, DeliveryResult("skipped", "briefing_changed"))
            return None
        try:
            today = now.astimezone(zone_for(timezone)).date()
            window = briefing_window(today, timezone)
        except ToolDataError:
            window = None
        if (
            window is None
            or window.date != row["local_date"]
            or (window.due, window.deadline) != (row["due_at"], row["deadline_at"])
            or not window.due <= now <= window.deadline
        ):
            await self._close(conn, row, now, DeliveryResult("skipped", "briefing_changed"))
            return None
        place = ConfirmedPlace(
            id=prefs["city_id"],
            label=prefs["city_label"],
            latitude=prefs["latitude"],
            longitude=prefs["longitude"],
        )
        return BriefingSeed(self.bot_id, row["actor_id"], place, window, now), prefs[
            "destination_chat_id"
        ]

    async def prepare_briefing(self, lease: Lease) -> BriefingSeed | None:
        async with self.pool.acquire() as conn, conn.transaction():
            row = await self._locked(conn, lease)
            briefing = await self._briefing(conn, row) if row is not None else None
            return briefing[0] if briefing else None

    async def authorize_briefing(self, lease: Lease, text: str) -> Dispatch | None:
        async with self.pool.acquire() as conn, conn.transaction():
            row = await self._locked(conn, lease)
            briefing = await self._briefing(conn, row) if row is not None else None
            if briefing is None:
                return None
            seed, chat_id = briefing
            now = seed.prepared_at
            budget = (row["lease_until"] - now).total_seconds() - SEND_TIMEOUT
            if budget <= 0:
                return None
            await self._begin_send(conn, row, now)
            return Dispatch(
                chat_id, text, seed.window.timezone, seed.window.due, False, budget, "briefing"
            )

    @staticmethod
    async def _begin_send(conn: asyncpg.Connection, row: asyncpg.Record, now: datetime) -> None:
        await conn.execute(
            """
            UPDATE outbound_attempts SET send_started_at = $3, outcome = 'sending'
            WHERE event_id = $1 AND number = $2
            """,
            row["id"],
            row["attempts"],
            now,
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
    if result.code in {"confirmation_lost", "briefing_revoked", "briefing_changed"}:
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
