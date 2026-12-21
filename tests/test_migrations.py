"""Run migrations through the real repository and an isolated PostgreSQL container."""

import asyncio
import os
from dataclasses import replace

import asyncpg
import pytest
from test_integration import database as database

from app import migrate
from app.context import Turn
from app.db import create_pool
from app.storage import Preferences, Repository

pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(
        os.environ.get("RUN_INTEGRATION") != "1", reason="Требуется PostgreSQL Docker"
    ),
]


async def test_empty_database_and_concurrent_startup(database):
    settings, *_ = database
    async with await create_pool(settings) as first, await create_pool(settings) as second:
        await asyncio.gather(
            Repository(first, settings).initialize(), Repository(second, settings).initialize()
        )
        expected = [(m.version, m.checksum) for m in migrate._load_migrations()]
        query = "SELECT version, checksum FROM schema_migrations ORDER BY version"
        assert [tuple(row) for row in await second.fetch(query)] == expected
        await Repository(first, settings).initialize()
        assert [tuple(row) for row in await second.fetch(query)] == expected
        async with Repository(first, settings).session(42) as user:
            assert await user.preferences() == Preferences("study", 0.3)
        assert (
            await first.fetchval("SELECT timezone FROM assistant_users WHERE user_id = 42") is None
        )


async def test_adopt_lab1_v2_without_changing_users_or_history(database):
    settings, *_ = database
    async with await create_pool(settings) as pool:
        for step in migrate._load_migrations()[:2]:
            await pool.execute(step.sql)
        await pool.execute(
            """
            CREATE TABLE lab_schema_version (version integer PRIMARY KEY);
            INSERT INTO lab_schema_version VALUES (2);
            INSERT INTO assistant_users (user_id, mode, temperature, translation_language)
                VALUES (41, 'translate', 0.7, 'немецкий'), (42, 'review', 1.0, NULL);
            INSERT INTO assistant_turns (user_id, user_text, assistant_text)
                VALUES (41, 'Раз', 'Один'), (42, 'Код', 'Пример'), (41, 'Два', 'Двое');
            """
        )
        repository = Repository(pool, settings)
        await repository.initialize()
        async with repository.session(41) as user:
            assert await user.preferences() == Preferences("translate", 0.7, "немецкий")
            assert await user.history() == [Turn("Раз", "Один"), Turn("Два", "Двое")]
        async with repository.session(42) as user:
            assert await user.preferences() == Preferences("review", 1.0)
            assert await user.history() == [Turn("Код", "Пример")]
        assert await pool.fetchval("SELECT max(version) FROM schema_migrations") == 10


async def test_bad_migration_rolls_back_ddl_and_versions_and_can_be_retried(database, monkeypatch):
    settings, *_ = database
    original = migrate._load_migrations()
    broken = replace(original[2], sql=original[2].sql + "\nSELECT missing_sql_function();")
    async with await create_pool(settings) as pool:
        repository = Repository(pool, settings)
        with monkeypatch.context() as patch:
            patch.setattr(migrate, "_load_migrations", lambda: (*original[:2], broken))
            with pytest.raises(asyncpg.UndefinedFunctionError):
                await repository.initialize()
        assert await pool.fetchval("SELECT to_regclass('schema_migrations')") is None
        assert await pool.fetchval("SELECT to_regclass('assistant_users')") is None
        await repository.initialize()
        assert await pool.fetchval("SELECT count(*) FROM schema_migrations") == 10


async def test_unknown_legacy_version_and_invalid_ledger_refuse_startup(database):
    settings, *_ = database
    async with await create_pool(settings) as pool:
        repository = Repository(pool, settings)
        await pool.execute(
            "CREATE TABLE lab_schema_version (version integer PRIMARY KEY); "
            "INSERT INTO lab_schema_version VALUES (99)"
        )
        with pytest.raises(migrate.MigrationError, match="Неизвестная версия"):
            await repository.initialize()
        assert await pool.fetchval("SELECT to_regclass('assistant_users')") is None
        await pool.execute("UPDATE lab_schema_version SET version = 2")
        with pytest.raises(migrate.MigrationError, match="не соответствует"):
            await repository.initialize()
        assert await pool.fetchval("SELECT to_regclass('schema_migrations')") is None
        await pool.execute("DROP TABLE lab_schema_version")
        await pool.execute("CREATE TABLE assistant_users (user_id bigint PRIMARY KEY)")
        with pytest.raises(migrate.MigrationError, match="без записи о версии"):
            await repository.initialize()
        await pool.execute("DROP TABLE assistant_users")
        await repository.initialize()
        for change in (
            "UPDATE schema_migrations SET checksum = repeat('0', 64) WHERE version = 2",
            "DELETE FROM schema_migrations WHERE version = 2",
            "INSERT INTO schema_migrations (version, checksum) VALUES (99, repeat('0', 64))",
        ):
            await pool.execute(change)
            with pytest.raises(migrate.MigrationError, match="контрольные суммы"):
                await repository.initialize()
            await pool.execute("DELETE FROM schema_migrations WHERE version IN (2, 99)")
            migration = migrate._load_migrations()[1]
            await pool.execute(
                "INSERT INTO schema_migrations (version, checksum) VALUES ($1, $2)",
                migration.version,
                migration.checksum,
            )
        await repository.initialize()


async def test_upgrade_v3_preserves_timezone_and_existing_dialogue(database, monkeypatch):
    settings, *_ = database
    migrations = migrate._load_migrations()
    async with await create_pool(settings) as pool:
        repository = Repository(pool, settings)
        with monkeypatch.context() as patch:
            patch.setattr(migrate, "_load_migrations", lambda: migrations[:3])
            await repository.initialize()
        await pool.execute(
            """
            INSERT INTO assistant_users (user_id, mode, temperature, translation_language, timezone)
                VALUES (41, 'translate', 0.7, 'немецкий', 'Europe/Berlin');
            INSERT INTO assistant_turns (user_id, user_text, assistant_text)
                VALUES (41, 'Раз', 'Один');
            """
        )
        await repository.initialize()
        assert await pool.fetchval("SELECT max(version) FROM schema_migrations") == 10
        assert await pool.fetchval("SELECT timezone FROM assistant_users WHERE user_id = 41") == (
            "Europe/Berlin"
        )
        assert await pool.fetchval("SELECT count(*) FROM reminders") == 0
        async with repository.session(41) as user:
            assert await user.preferences() == Preferences("translate", 0.7, "немецкий")
            assert await user.history() == [Turn("Раз", "Один")]


async def test_v5_upgrade_keeps_cards_and_initializes_private_routing(database, monkeypatch):
    from app.reminders import ReminderActions

    settings, *_ = database
    migrations = migrate._load_migrations()
    async with await create_pool(settings) as pool:
        repository = Repository(pool, settings)
        with monkeypatch.context() as patch:
            patch.setattr(migrate, "_load_migrations", lambda: migrations[:5])
            await repository.initialize()
        await pool.execute("""
            INSERT INTO assistant_users (user_id,timezone) VALUES (41,'Europe/Moscow');
            INSERT INTO pending_reminders
              (id,bot_id,update_id,owner_id,text,remind_at,timezone,expires_at)
              VALUES (gen_random_uuid(),1,1,41,'тест','2090-01-01T10:00Z','Europe/Moscow',
                      clock_timestamp()+interval '5 minutes')
            """)
        await asyncio.gather(repository.initialize(), repository.initialize())
        assert await pool.fetchval("SELECT timezone_revision FROM assistant_users") == 0
        assert await pool.fetchval("SELECT count(*) FROM agent_clarifications") == 0
        actions = ReminderActions(pool, settings.bot_token)
        await actions.set_timezone(41, "UTC")
        assert await pool.fetchval("SELECT timezone_revision FROM assistant_users") == 1
        assert await pool.fetchval("SELECT timezone FROM pending_reminders") == "Europe/Moscow"


async def test_v6_preserves_history_and_detects_structural_drift(database, monkeypatch):
    settings, *_ = database
    migrations = migrate._load_migrations()
    async with await create_pool(settings) as pool:
        repository = Repository(pool, settings)
        with monkeypatch.context() as patch:
            patch.setattr(migrate, "_load_migrations", lambda: migrations[:6])
            await repository.initialize()
        await pool.execute("""
            INSERT INTO assistant_users (user_id) VALUES (9);
            INSERT INTO agent_decisions(bot_id,owner_id,observed_at,duration_ms,action,tools,
                 arguments,verification,outcome,reason)
            VALUES (1,9,now(),1,'respond','{}','','not_required','ok','ordinary');
            INSERT INTO agent_clarifications(bot_id,owner_id,update_id,request,question,expires_at)
            VALUES (1,9,2,'погода','где?',now()+interval '1 minute')""")
        await repository.initialize()
        assert tuple(await pool.fetchrow("SELECT update_id,delivery FROM agent_decisions")) == (
            None,
            None,
        )
        assert await pool.fetchval("SELECT request FROM agent_clarifications") == "погода"
        for change in (
            "ALTER TABLE assistant_users ALTER COLUMN temperature TYPE numeric(3,2)",
            "ALTER TABLE delivery_jobs ALTER COLUMN state DROP NOT NULL",
            "ALTER TABLE delivery_jobs DROP CONSTRAINT delivery_jobs_bot_id_update_id_key",
            "DROP INDEX pending_reminders_one_proposal",
        ):
            async with pool.acquire() as conn:
                tx = conn.transaction()
                await tx.start()
                try:
                    await conn.execute(change)
                    assert not await conn.fetchval(migrate.SCHEMA_CHECK), change
                finally:
                    await tx.rollback()
        assert await pool.fetchval(migrate.SCHEMA_CHECK)


async def test_upgrade_v7_preserves_old_buttons_and_allows_two_cards(database, monkeypatch):
    from app.agent_audit import RequestOwner, consume_weather_choice, save_weather_choice

    settings, *_ = database
    migrations = migrate._load_migrations()
    async with await create_pool(settings) as pool:
        repository = Repository(pool, settings)
        with monkeypatch.context() as patch:
            patch.setattr(migrate, "_load_migrations", lambda: migrations[:7])
            await repository.initialize()
        await pool.execute("INSERT INTO assistant_users (user_id) VALUES (9)")
        old = await pool.fetchval("""INSERT INTO weather_choices
            VALUES(gen_random_uuid(),1,9,'Казань',ARRAY[1,2],now()+interval '1 minute')
            RETURNING id""")
        await repository.initialize()
        owner = RequestOwner(1, 9, 10)
        await save_weather_choice(pool, owner, "Омск", [3], labels=["город"], slot=1)
        assert await consume_weather_choice(pool, owner, old, 2) == ("Казань", 2)
        assert await pool.fetchval("SELECT slot FROM weather_choices") == 1
        with pytest.raises(asyncpg.CheckViolationError):
            await save_weather_choice(pool, owner, "Омск", [3], labels=[], slot=1)


async def test_v8_queue_survives_without_replaying_undated_question(database, monkeypatch):
    from app.agent_audit import RequestOwner
    from app.clarifications import routing_state
    from app.jobs import restore

    settings, *_ = database
    migrations = migrate._load_migrations()
    async with await create_pool(settings) as pool:
        repository = Repository(pool, settings)
        with monkeypatch.context() as patch:
            patch.setattr(migrate, "_load_migrations", lambda: migrations[:8])
            await repository.initialize()
        await pool.execute("""
            INSERT INTO assistant_users (user_id,timezone) VALUES (9,'Europe/Berlin');
            INSERT INTO agent_clarifications(bot_id,owner_id,update_id,request,question,expires_at)
            VALUES (1,9,2,'Напомни завтра','Во сколько?',now()+interval '1 minute');
            INSERT INTO delivery_jobs(bot_id,owner_id,update_id,message_id,body)
            VALUES (1,9,3,7,'в 19 часов')""")
        await asyncio.gather(repository.initialize(), repository.initialize())
        state = await routing_state(pool, RequestOwner(1, 9, 3))
        assert not state.pending and state.zone == "Europe/Berlin"
        row = await pool.fetchrow("SELECT * FROM delivery_jobs WHERE update_id=3")
        message = restore(row).message
        assert message.date == row["created"] and message.text == "в 19 часов"
        assert message.chat.id == 9
