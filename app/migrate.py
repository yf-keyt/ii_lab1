"""Подготовка схемы приложения под одной транзакционной блокировкой."""

from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path

import asyncpg

# Same lock as the Lab 1 initializer.
SCHEMA_LOCK = -901201
MIGRATION_FILES = (
    "001_dialogue.sql",
    "002_translation_language.sql",
    "003_user_timezone.sql",
    "004_reminders.sql",
    "005_agent_audit.sql",
    "006_clarifications.sql",
    "007_delivery.sql",
)

SCHEMA_CHECK = """
SELECT (SELECT array_agg(version ORDER BY version) FROM schema_migrations)
    = ARRAY[1,2,3,4,5,6,7]
AND NOT EXISTS (
    SELECT u.user_id,u.mode,u.temperature,u.translation_language,u.timezone,u.timezone_revision,
           t.user_id,t.id,t.user_text,t.assistant_text,
           c.owner_id,c.bot_id,c.update_id,c.request,c.question,c.expires_at,
           p.id,p.bot_id,p.owner_id,p.update_id,p.text,p.remind_at,p.timezone,p.state,
           p.expires_at,p.proof_hash,r.id,r.action_id,r.owner_id,r.text,r.remind_at,r.timezone,
           w.bot_id,w.owner_id,w.id,w.city,w.location_ids,w.expires_at,
           a.id,a.bot_id,a.owner_id,a.observed_at,a.duration_ms,a.action,a.tools,a.arguments,
           a.verification,a.outcome,a.reason,a.delivery,a.update_id,
           j.seq,j.bot_id,j.update_id,j.owner_id,j.body,j.message_id,j.created,j.due,
           j.callback_id,j.state,j.attempts,j.part,j.payload,j.original_update
    FROM assistant_users u,assistant_turns t,agent_clarifications c,pending_reminders p,
         reminders r,weather_choices w,agent_decisions a,delivery_jobs j WHERE false
)
AND to_regprocedure('public.consume_reminder(uuid,text,text,timestamptz)') IS NOT NULL
AND NOT EXISTS (
    SELECT FROM (VALUES
       ('delivery_jobs'::regclass,'UNIQUE (bot_id, update_id)'),
       ('assistant_users'::regclass,'PRIMARY KEY (user_id)'),
       ('reminders'::regclass,'UNIQUE (action_id)'),
       ('pending_reminders'::regclass,'UNIQUE (bot_id, update_id)'),
       ('agent_clarifications'::regclass,'PRIMARY KEY (bot_id, owner_id)')
    ) AS required(tbl,definition)
    WHERE NOT EXISTS (SELECT FROM pg_constraint
                      WHERE conrelid=tbl AND pg_get_constraintdef(oid)=definition)
)
"""

V2_COLUMNS = {
    ("assistant_users", "user_id"): ("bigint", False),
    ("assistant_users", "mode"): ("text", False),
    ("assistant_users", "temperature"): ("numeric(2,1)", False),
    ("assistant_users", "translation_language"): ("text", True),
    ("assistant_turns", "id"): ("bigint", False),
    ("assistant_turns", "user_id"): ("bigint", False),
    ("assistant_turns", "user_text"): ("text", False),
    ("assistant_turns", "assistant_text"): ("text", False),
    ("assistant_turns", "created_at"): ("timestamp with time zone", False),
}


class MigrationError(RuntimeError):
    """Безопасное описание ошибки версии или целостности схемы."""


@dataclass(frozen=True)
class Migration:
    version: int
    sql: str

    @property
    def checksum(self) -> str:
        # read_text normalizes line endings across working copies.
        return sha256(self.sql.encode("utf-8")).hexdigest()


def _load_migrations() -> tuple[Migration, ...]:
    directory = Path(__file__).with_name("migrations")
    return tuple(
        Migration(version, (directory / name).read_text(encoding="utf-8"))
        for version, name in enumerate(MIGRATION_FILES, start=1)
    )


async def _check_v2(connection: asyncpg.Connection) -> None:
    rows = await connection.fetch(
        """
        SELECT c.relname, a.attname, format_type(a.atttypid, a.atttypmod) AS type, a.attnotnull
        FROM pg_attribute a
        JOIN pg_class c ON c.oid = a.attrelid
        WHERE c.oid IN (to_regclass('assistant_users'), to_regclass('assistant_turns'))
          AND c.relkind = 'r' AND a.attnum > 0 AND NOT a.attisdropped
        """
    )
    columns = {
        (row["relname"], row["attname"]): (row["type"], not row["attnotnull"]) for row in rows
    }
    if columns != V2_COLUMNS:
        raise MigrationError("Структура таблиц ЛР1 не соответствует версии 2.")


async def _legacy_version(connection: asyncpg.Connection) -> int:
    if await connection.fetchval("SELECT to_regclass('lab_schema_version') IS NOT NULL"):
        rows = await connection.fetch("SELECT version FROM lab_schema_version")
        versions = {row["version"] for row in rows}
        if versions not in ({1}, {2}):
            raise MigrationError("Неизвестная версия схемы ЛР1.")
        return versions.pop()
    if await connection.fetchval(
        "SELECT to_regclass('assistant_users') IS NOT NULL "
        "OR to_regclass('assistant_turns') IS NOT NULL"
    ):
        raise MigrationError("Таблицы ЛР1 существуют без записи о версии.")
    return 0


async def migrate(pool: asyncpg.Pool) -> None:
    migrations = _load_migrations()
    async with pool.acquire(timeout=5) as connection, connection.transaction():
        await connection.execute("SELECT pg_advisory_xact_lock($1::bigint)", SCHEMA_LOCK)
        if await connection.fetchval("SELECT to_regclass('schema_migrations') IS NOT NULL"):
            rows = await connection.fetch(
                "SELECT version, checksum FROM schema_migrations ORDER BY version"
            )
            applied = [(row["version"], row["checksum"]) for row in rows]
            expected = [(m.version, m.checksum) for m in migrations[: len(applied)]]
            if not applied or applied != expected:
                raise MigrationError("Версии или контрольные суммы миграций не совпадают.")
            first = len(applied)
        else:
            legacy = await _legacy_version(connection)
            if legacy < 2:
                # A known v1 may lack the turns table and its index. v1 DDL is idempotent.
                for migration in migrations[:2]:
                    await connection.execute(migration.sql)
            await _check_v2(connection)
            await connection.execute(
                """
                CREATE TABLE schema_migrations (
                    version integer PRIMARY KEY CHECK (version > 0),
                    checksum text NOT NULL CHECK (char_length(checksum) = 64),
                    applied_at timestamptz NOT NULL DEFAULT now()
                )
                """
            )
            await connection.executemany(
                "INSERT INTO schema_migrations (version, checksum) VALUES ($1, $2)",
                [(m.version, m.checksum) for m in migrations[:2]],
            )
            first = 2

        for migration in migrations[first:]:
            await connection.execute(migration.sql)
            await connection.execute(
                "INSERT INTO schema_migrations (version, checksum) VALUES ($1, $2)",
                migration.version,
                migration.checksum,
            )
        if len(migrations) == len(MIGRATION_FILES):
            try:
                valid = await connection.fetchval(SCHEMA_CHECK)
            except asyncpg.PostgresError as exc:
                raise MigrationError("Не удалось проверить структуру БД.") from exc
            if not valid:
                raise MigrationError("Нарушена структура БД.")
