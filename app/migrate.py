"""Подготовка схемы приложения под одной транзакционной блокировкой."""

from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path

import asyncpg

from app.materials import MATERIAL_INDEX_SCHEMA, sync_material_index

# Same lock as the Lab 1 initializer.
SCHEMA_LOCK = -901201
MIGRATION_FILES = (
    "001_dialogue.sql",
    "002_translation_language.sql",
    "003_user_timezone.sql",
    "004_reminders.sql",
    "005_agent_audit.sql",
    "006_materials.sql",
    "007_traces_and_notifications.sql",
    "008_outbound.sql",
    "009_briefing.sql",
    "010_clarifications.sql",
    "011_delivery.sql",
    "012_city_choices.sql",
    "013_delivery_timestamp.sql",
    "014_clarification_time.sql",
)

# Versions 1–5 are common. Lab 2 later issued its own 6–10, with different SQL.
# Only this exact prefix may be mapped to the corresponding Lab 3 versions.
LAB2_VERSIONS = {6: 10, 7: 11, 8: 12, 9: 13, 10: 14}

# Static schema contract at startup. A '?' denotes a nullable column.
SCHEMA_CHECK = """
WITH required(tbl,kind,names) AS (VALUES
    ('traces','uuid','trace_id request_id'),
    ('traces','bigint','actor_id bot_id'),
    ('spans','uuid','trace_id span_id parent_span_id?'),
    ('material_sections','tsvector','search_vector'),
    ('notification_preferences','bigint','bot_id actor_id destination_chat_id briefing_revision'),
    ('notification_preferences','timestamptz','briefing_enabled_at?'),
    ('notification_city_choices','uuid','id'),
    ('outbound_events','uuid','id reminder_id? lease_owner? lease_token?'),
    ('outbound_events','bigint','actor_id bot_id briefing_revision?'),
    ('outbound_events','date','local_date?'),
    ('outbound_events','timestamptz','due_at deadline_at next_attempt_at lease_until?'),
    ('outbound_attempts','uuid','event_id token'),
    ('assistant_users','bigint','user_id timezone_revision'),
    ('assistant_users','numeric(2,1)','temperature'),
    ('assistant_users','text','mode translation_language? timezone?'),
    ('assistant_turns','bigint','id user_id'),
    ('assistant_turns','text','user_text assistant_text'),
    ('assistant_turns','timestamptz','created_at'),
    ('agent_clarifications','bigint','bot_id owner_id update_id'),
    ('agent_clarifications','text','request question'),
    ('agent_clarifications','timestamptz','expires_at reference_at?'),
    ('pending_reminders','uuid','id'),
    ('pending_reminders','bigint','bot_id update_id owner_id'),
    ('pending_reminders','text','text timezone state proof_hash?'),
    ('pending_reminders','timestamptz','remind_at expires_at'),
    ('reminders','uuid','id action_id'),
    ('reminders','bigint','owner_id'),
    ('reminders','text','text timezone'),
    ('reminders','timestamptz','remind_at'),
    ('weather_choices','uuid','id'),
    ('weather_choices','bigint','bot_id owner_id update_id?'),
    ('weather_choices','smallint','slot'),
    ('weather_choices','text[]','labels?'),
    ('weather_choices','bigint[]','location_ids'),
    ('weather_choices','text','city'),
    ('weather_choices','timestamptz','expires_at'),
    ('agent_decisions','bigint','id bot_id owner_id update_id?'),
    ('agent_decisions','timestamptz','observed_at'),
    ('agent_decisions','integer','duration_ms'),
    ('agent_decisions','text','action arguments verification outcome reason delivery?'),
    ('agent_decisions','text[]','tools'),
    ('delivery_jobs','bigint','seq bot_id update_id owner_id message_id original_update? chat_id?'),
    ('delivery_jobs','text','body? callback_id? state'),
    ('delivery_jobs','integer','part attempts'),
    ('delivery_jobs','jsonb','payload?'),
    ('delivery_jobs','timestamptz','due created message_date?')
)
SELECT (SELECT array_agg(version ORDER BY version) FROM schema_migrations)
    = ARRAY(SELECT generate_series(1,$1::integer))
AND NOT EXISTS (
    SELECT FROM required CROSS JOIN LATERAL unnest(string_to_array(names,' ')) AS cols(col)
    WHERE NOT EXISTS (
        SELECT FROM pg_attribute a
        WHERE a.attrelid=to_regclass(tbl) AND a.attname=rtrim(col,'?')::name
        AND NOT a.attisdropped AND a.attnotnull=(right(col,1)<>'?')
        AND format_type(a.atttypid,a.atttypmod) =
            CASE WHEN kind='timestamptz' THEN 'timestamp with time zone' ELSE kind END
    )
)
AND EXISTS (
    SELECT FROM pg_index WHERE indexrelid=to_regclass('pending_reminders_one_proposal')
      AND indrelid=to_regclass('pending_reminders') AND indisvalid AND indisunique
      AND indpred IS NOT NULL
)
AND to_regprocedure('public.consume_reminder(uuid,text,text,timestamptz)') IS NOT NULL
AND NOT EXISTS (
    SELECT FROM (VALUES
       ('outbound_events'::regclass,'UNIQUE (kind, reminder_id)'),
       ('outbound_events'::regclass,'UNIQUE (kind, bot_id, actor_id, local_date)'),
       ('outbound_attempts'::regclass,'PRIMARY KEY (event_id, number)'),
       ('notification_preferences'::regclass,'PRIMARY KEY (bot_id, actor_id)'),
       ('weather_choices'::regclass,'UNIQUE (bot_id, owner_id, slot)'),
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


async def _applied_versions(
    connection: asyncpg.Connection, migrations: tuple[Migration, ...]
) -> set[int]:
    rows = await connection.fetch(
        "SELECT version, checksum FROM schema_migrations ORDER BY version"
    )
    applied = [(row["version"], row["checksum"]) for row in rows]
    if applied and applied == [(m.version, m.checksum) for m in migrations[: len(applied)]]:
        return {version for version, _ in applied}
    checksums = {m.version: m.checksum for m in migrations}
    if len(applied) in LAB2_VERSIONS and all(
        version == position and checksums.get(LAB2_VERSIONS.get(version, version)) == checksum
        for position, (version, checksum) in enumerate(applied, start=1)
    ):
        # First move 10 to 14 to free the destination of 6. Preserve applied_at,
        # checksums and data. A later error rolls this change back with the DDL.
        await connection.executemany(
            "UPDATE schema_migrations SET version=$2 WHERE version=$1",
            [(old, new) for old, new in reversed(LAB2_VERSIONS.items()) if old <= len(applied)],
        )
        return {LAB2_VERSIONS.get(version, version) for version, _ in applied}
    raise MigrationError("Версии или контрольные суммы миграций не совпадают.")


async def migrate(pool: asyncpg.Pool) -> None:
    migrations = _load_migrations()
    async with pool.acquire(timeout=5) as connection, connection.transaction():
        await connection.execute("SELECT pg_advisory_xact_lock($1::bigint)", SCHEMA_LOCK)
        if await connection.fetchval("SELECT to_regclass('schema_migrations') IS NOT NULL"):
            completed = await _applied_versions(connection, migrations)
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
            completed = {1, 2}

        for migration in migrations:
            if migration.version in completed:
                continue
            await connection.execute(migration.sql)
            await connection.execute(
                "INSERT INTO schema_migrations (version, checksum) VALUES ($1, $2)",
                migration.version,
                migration.checksum,
            )
        if len(migrations) == len(MIGRATION_FILES):
            try:
                valid = await connection.fetchval(SCHEMA_CHECK, len(migrations))
            except asyncpg.PostgresError as exc:
                raise MigrationError("Не удалось проверить структуру БД.") from exc
            if not valid:
                raise MigrationError("Нарушена структура БД.")
        if len(migrations) >= MATERIAL_INDEX_SCHEMA:
            await sync_material_index(connection)
