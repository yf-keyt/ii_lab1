"""Both published migration histories must converge on the same PostgreSQL schema."""

import asyncio
import os
from pathlib import Path

import pytest
from test_integration import database as database

from app import migrate
from app.db import create_pool
from app.storage import Repository

pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(os.environ.get("RUN_INTEGRATION") != "1", reason="PostgreSQL Docker"),
]


@pytest.fixture
def lab2():
    directory = Path(migrate.__file__).parent / "migrations"
    names = (
        "010_clarifications.sql",
        "011_delivery.sql",
        "012_city_choices.sql",
        "013_delivery_timestamp.sql",
        "014_clarification_time.sql",
    )
    return migrate._load_migrations()[:5] + tuple(
        migrate.Migration(i, (directory / name).read_text(encoding="utf-8"))
        for i, name in enumerate(names, 6)
    )


async def install(pool, steps):
    await pool.execute(
        """CREATE TABLE schema_migrations (
           version integer PRIMARY KEY CHECK (version > 0),
           checksum text NOT NULL CHECK (char_length(checksum) = 64),
           applied_at timestamptz NOT NULL DEFAULT now())"""
    )
    for step in steps:
        await pool.execute(step.sql)
        await pool.execute(
            "INSERT INTO schema_migrations(version,checksum) VALUES($1,$2)",
            step.version,
            step.checksum,
        )
    await pool.execute(
        """INSERT INTO assistant_users(user_id,timezone) VALUES(42,'Europe/Moscow');
           INSERT INTO assistant_turns(user_id,user_text,assistant_text)
           VALUES(42,'вопрос','ответ');
           INSERT INTO pending_reminders(id,bot_id,update_id,owner_id,text,remind_at,timezone,
                expires_at,state,proof_hash)
           VALUES(gen_random_uuid(),1,1,42,'задача',now()+interval '1 day','UTC',
                  now()+interval '1 minute','completed',repeat('0',64));
           INSERT INTO reminders(id,action_id,owner_id,text,remind_at,timezone)
           SELECT gen_random_uuid(),id,owner_id,text,remind_at,timezone FROM pending_reminders;
           INSERT INTO weather_choices(id,bot_id,owner_id,city,location_ids,expires_at)
           VALUES(gen_random_uuid(),1,42,'Казань',ARRAY[1,2],now()+interval '5 minutes')"""
    )


@pytest.mark.parametrize(
    "version,old_lab3", [(v, False) for v in range(6, 11)] + [(v, True) for v in (9, 10, 12, 13)]
)
async def test_two_upgrades_converge_without_losing_state(database, lab2, version, old_lab3):
    settings, *_ = database
    async with await create_pool(settings) as a, await create_pool(settings) as b:
        await install(a, migrate._load_migrations()[:version] if old_lab3 else lab2[:version])
        if version == 13:
            await a.execute(
                """INSERT INTO agent_clarifications
                   (bot_id,owner_id,update_id,request,question,expires_at)
                   VALUES (1,42,12,'Напомни завтра','Когда?',now()+interval '2 minutes')"""
            )
        if old_lab3:
            await a.execute(
                """INSERT INTO notification_preferences
                   (bot_id,actor_id,destination_chat_id,destination_observed_at,destination_update_id)
                   VALUES (1,42,99,now(),1)"""
            )
        if not old_lab3 and version >= 7:
            await a.execute(
                """INSERT INTO delivery_jobs(bot_id,owner_id,update_id,message_id,body)
                   VALUES(1,42,33,1,'очередь')"""
            )
        before = dict(await a.fetch("SELECT checksum,applied_at FROM schema_migrations"))
        await asyncio.gather(
            Repository(a, settings).initialize(), Repository(b, settings).initialize()
        )
        await migrate.migrate(a)
        rows = await a.fetch("SELECT * FROM schema_migrations ORDER BY version")
        assert len(rows) == len(migrate.MIGRATION_FILES)
        assert [(r["version"], r["checksum"]) for r in rows] == [
            (m.version, m.checksum) for m in migrate._load_migrations()
        ]
        assert before.items() <= {(r["checksum"], r["applied_at"]) for r in rows}
        assert await a.fetchval("SELECT text FROM reminders WHERE owner_id=42") == "задача"
        if version == 13:
            from app.agent_audit import RequestOwner
            from app.clarifications import routing_state

            state = await routing_state(a, RequestOwner(1, 42, 13))
            assert state.pending is None
            assert state.zone == "Europe/Moscow"
        assert await a.fetchval("SELECT user_text FROM assistant_turns") == "вопрос"
        assert await a.fetchval("SELECT location_ids FROM weather_choices WHERE slot=0") == [1, 2]
        assert await a.fetchval("SELECT count(*) FROM material_sections") > 0
        if not old_lab3 and version >= 7:
            assert await a.fetchval("SELECT body FROM delivery_jobs") == "очередь"
        if old_lab3:
            assert (
                await a.fetchval("SELECT destination_chat_id FROM notification_preferences") == 99
            )


async def test_foreign_or_damaged_lab2_is_never_relabelled(database, lab2):
    settings, *_ = database
    async with await create_pool(settings) as pool:
        await install(pool, lab2)
        query = "SELECT * FROM schema_migrations ORDER BY version"
        await pool.execute("UPDATE schema_migrations SET checksum=repeat('a',64) WHERE version=7")
        bad = await pool.fetch(query)
        with pytest.raises(migrate.MigrationError):
            await migrate.migrate(pool)
        assert await pool.fetch(query) == bad
        await pool.execute(
            "UPDATE schema_migrations SET checksum=$1 WHERE version=7", lab2[6].checksum
        )
        await pool.execute("ALTER TABLE delivery_jobs DROP COLUMN attempts")
        before = await pool.fetch(query)
        with pytest.raises(migrate.MigrationError, match="структур"):
            await migrate.migrate(pool)
        assert await pool.fetch(query) == before
        assert await pool.fetchval("SELECT to_regclass('outbound_events')") is None
