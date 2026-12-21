"""Подготовка, подтверждение и атомарная запись напоминаний."""

from dataclasses import dataclass, field, replace
from datetime import datetime
from hashlib import sha256
from hmac import digest
from uuid import UUID, uuid4

import asyncpg
from pydantic import TypeAdapter, ValidationError

from app.clarifications import RoutingState
from app.reminder_time import ReminderQuery, ReminderReceipt, ReminderText, normalize_time, zone_for
from app.tool_contracts import ToolDataError

PROOF_KEYS = {"itmo.reminder/action", "itmo.reminder/proof"}
TEXT = TypeAdapter(ReminderText)


@dataclass(frozen=True)
class Proposal:
    id: UUID
    text: str
    remind_at: datetime
    timezone: str
    state: str


@dataclass(frozen=True)
class AuthorizedReminder:
    query: ReminderQuery
    metadata: dict[str, str] = field(repr=False)


class ReminderActions:
    """Операции бота. Ключ подтверждения остаётся в процессе Telegram."""

    def __init__(self, pool: asyncpg.Pool, secret: str):
        self.pool = pool
        self._secret = secret.encode("utf-8")

    def _proof(self, action_id: UUID) -> str:
        return digest(self._secret, b"itmo/mcp/add_reminder/v1\0" + action_id.bytes, "sha256").hex()

    async def timezone_for(self, owner_id: int) -> str | None:
        return await self.pool.fetchval(
            "SELECT timezone FROM assistant_users WHERE user_id = $1", owner_id
        )

    async def set_timezone(self, owner_id: int, zone_name: str) -> bool:
        """Return whether a change revoked any still-unconfirmed cards."""
        zone = zone_for(zone_name)
        async with self.pool.acquire(timeout=5) as conn, conn.transaction():
            changed = await conn.fetchval(
                """
                INSERT INTO assistant_users (user_id, timezone) VALUES ($1, $2)
                ON CONFLICT (user_id) DO UPDATE SET timezone = EXCLUDED.timezone,
                    timezone_revision = assistant_users.timezone_revision + 1
                WHERE assistant_users.timezone IS DISTINCT FROM EXCLUDED.timezone
                RETURNING user_id
                """,
                owner_id,
                zone.key,
            )
            if changed is None:
                return False
            await conn.execute("DELETE FROM agent_clarifications WHERE owner_id=$1", owner_id)
            # decide() locks the same proposal row. If confirmation wins, its
            # exact instant is binding, even while the MCP write is in flight.
            cancelled = await conn.fetchval(
                """UPDATE pending_reminders SET state='cancelled'
                   WHERE owner_id=$1 AND state='pending' RETURNING true""",
                owner_id,
            )
            return bool(cancelled)

    async def prepare(
        self, bot_id: int, update_id: int, owner_id: int, text: str, requested_at: str
    ) -> Proposal:
        async with self.pool.acquire(timeout=5) as conn:
            return await self.prepare_on(conn, bot_id, update_id, owner_id, text, requested_at)

    async def prepare_on(
        self,
        conn: asyncpg.Connection,
        bot_id: int,
        update_id: int,
        owner_id: int,
        text: str,
        requested_at: str,
        *,
        state: RoutingState | None = None,
    ) -> Proposal:
        async with conn.transaction():
            await conn.execute(
                "INSERT INTO assistant_users (user_id) VALUES ($1) ON CONFLICT DO NOTHING",
                owner_id,
            )
            # Serialize preparations and zone changes for the same owner.
            if state is not None:
                await state.verify_locked(conn, bot_id, owner_id)
                zone_name = state.zone
            else:
                zone_name = await conn.fetchval(
                    "SELECT timezone FROM assistant_users WHERE user_id = $1 FOR UPDATE", owner_id
                )
            existing = await conn.fetchrow(
                "SELECT * FROM pending_reminders WHERE bot_id = $1 AND update_id = $2",
                bot_id,
                update_id,
            )
            if existing is not None:
                proposal = self._owned(existing, owner_id)
                now = await conn.fetchval("SELECT clock_timestamp()")
                if proposal.state == "pending" and existing["expires_at"] <= now:
                    return replace(proposal, state="expired")
                return proposal
            try:
                text = TEXT.validate_python(text, strict=True)
            except ValidationError:
                raise ToolDataError("invalid_arguments") from None
            moment, zone = normalize_time(requested_at, zone_name)
            now = await conn.fetchval("SELECT clock_timestamp()")
            if moment <= now:
                raise ToolDataError("reminder_past")

            await conn.execute(
                """
                UPDATE pending_reminders
                SET state = CASE WHEN expires_at <= $3 THEN 'expired' ELSE 'cancelled' END
                WHERE bot_id = $1 AND owner_id = $2 AND state = 'pending'
                """,
                bot_id,
                owner_id,
                now,
            )
            row = await conn.fetchrow(
                """
                INSERT INTO pending_reminders
                    (id, bot_id, update_id, owner_id, text, remind_at, timezone, expires_at)
                VALUES ($1, $2, $3, $4, $5, $6, $7,
                        LEAST($6, $8::timestamptz + interval '5 minutes'))
                ON CONFLICT (bot_id, update_id) DO NOTHING
                RETURNING *
                """,
                uuid4(),
                bot_id,
                update_id,
                owner_id,
                text,
                moment,
                zone,
                now,
            )
            if row is None:
                # A conflicting identity is not a valid replay. Roll back supersession.
                raise ToolDataError("confirmation_denied")
            await conn.execute(
                "DELETE FROM agent_clarifications WHERE bot_id=$1 AND owner_id=$2",
                bot_id,
                owner_id,
            )
            return self._owned(row, owner_id)

    @staticmethod
    def _owned(row: asyncpg.Record | None, owner_id: int) -> Proposal:
        if row is None or row["owner_id"] != owner_id:
            raise ToolDataError("confirmation_denied")
        return Proposal(row["id"], row["text"], row["remind_at"], row["timezone"], row["state"])

    async def decide(
        self, bot_id: int, owner_id: int, action_id: UUID, *, confirm: bool
    ) -> AuthorizedReminder | None:
        async with self.pool.acquire(timeout=5) as conn, conn.transaction():
            row = await conn.fetchrow(
                "SELECT * FROM pending_reminders WHERE id = $1 AND bot_id = $2 FOR UPDATE",
                action_id,
                bot_id,
            )
            proposal = self._owned(row, owner_id)
            if proposal.state == "cancelled":
                if not confirm:
                    return None
                raise ToolDataError("confirmation_denied")
            now = await conn.fetchval("SELECT clock_timestamp()")
            if proposal.state == "expired":
                raise ToolDataError("confirmation_expired")
            if proposal.state != "completed" and row["expires_at"] <= now:
                await conn.execute(
                    """
                    UPDATE pending_reminders SET state = 'expired', proof_hash = NULL WHERE id = $1
                    """,
                    action_id,
                )
            elif not confirm:
                if proposal.state != "pending":
                    raise ToolDataError("confirmation_denied")
                await conn.execute(
                    "UPDATE pending_reminders SET state = 'cancelled' WHERE id = $1", action_id
                )
                return None

            else:
                proof = self._proof(action_id)
                fingerprint = sha256(proof.encode("ascii")).hexdigest()
                if proposal.state == "pending":
                    await conn.execute(
                        """
                        UPDATE pending_reminders SET state = 'confirmed', proof_hash = $2
                        WHERE id = $1
                        """,
                        action_id,
                        fingerprint,
                    )
                elif row["proof_hash"] != fingerprint:
                    raise ToolDataError("confirmation_denied")
                return AuthorizedReminder(
                    query=ReminderQuery(
                        text=proposal.text, remind_at=proposal.remind_at.isoformat()
                    ),
                    metadata={"itmo.reminder/action": str(action_id), "itmo.reminder/proof": proof},
                )
        raise ToolDataError("confirmation_expired")


def proof_from_metadata(metadata: dict | None) -> tuple[UUID, str]:
    if not metadata or not PROOF_KEYS <= metadata.keys():
        raise ToolDataError("confirmation_denied")
    try:
        action = UUID(metadata["itmo.reminder/action"])
        proof = metadata["itmo.reminder/proof"]
        if (
            not isinstance(proof, str)
            or len(proof) != 64
            or any(c not in "0123456789abcdef" for c in proof)
        ):
            raise ValueError
    except (AttributeError, TypeError, ValueError):
        raise ToolDataError("confirmation_denied") from None
    return action, sha256(proof.encode("ascii")).hexdigest()


class ReminderWriter:
    """Операция сервера, требующая только EXECUTE на функции PostgreSQL."""

    def __init__(self, pool: asyncpg.Pool):
        self.pool = pool

    async def consume(self, query: ReminderQuery, metadata: dict | None) -> ReminderReceipt:
        action, fingerprint = proof_from_metadata(metadata)
        try:
            row = await self.pool.fetchrow(
                "SELECT * FROM public.consume_reminder($1, $2, $3, $4)",
                action,
                fingerprint,
                query.text,
                datetime.fromisoformat(query.remind_at),
            )
        except (asyncpg.PostgresError, asyncpg.InterfaceError, TimeoutError, OSError):
            raise ToolDataError("reminder_unavailable") from None
        if row["outcome"] == "denied":
            raise ToolDataError("confirmation_denied")
        if row["outcome"] == "expired":
            raise ToolDataError("confirmation_expired")
        return ReminderReceipt(
            reminder_id=row["reminder_id"],
            remind_at=row["remind_at"],
            timezone=row["timezone"],
            created=row["created"],
        )
