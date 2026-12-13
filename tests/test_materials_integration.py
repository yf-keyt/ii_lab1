import asyncio
import json
import os
from dataclasses import replace

import asyncpg
import pytest
from test_integration import database as database

from app import migrate
from app.access_policy import Access, Component, Intent
from app.agent_mcp import MCPTools, ReadCall, server_parameters
from app.db import create_pool
from app.materials import (
    MATERIALS_URI,
    SEARCH_TOOL,
    MaterialCatalog,
    MaterialSearchResult,
    load_corpus,
)
from app.specialists import json_resource
from app.storage import Repository

pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(
        os.environ.get("RUN_INTEGRATION") != "1", reason="Требуется PostgreSQL Docker"
    ),
]
KNOWLEDGE = Access(Component.KNOWLEDGE, Intent.USER_QUERY)


async def search(client, text, limit=3):
    results = await client.read(
        (ReadCall(SEARCH_TOOL, {"query": text, "limit": limit}),), access=KNOWLEDGE
    )
    return results[0]


async def test_search_over_stdio_with_limited_pg_role_and_real_index(database, monkeypatch):
    settings, *_ = database
    async with await create_pool(settings) as first, await create_pool(settings) as second:
        migrations = migrate._load_migrations()
        with monkeypatch.context() as patch:
            patch.setattr(migrate, "_load_migrations", lambda: migrations[:5])
            await Repository(first, settings).initialize()
        await first.execute(
            "INSERT INTO assistant_users (user_id) VALUES (41); "
            "INSERT INTO assistant_turns (user_id, user_text, assistant_text) VALUES (41, 'a', 'b')"
        )
        await asyncio.gather(
            Repository(first, settings).initialize(),
            Repository(second, settings).initialize(),
        )
        assert await second.fetchval("SELECT assistant_text FROM assistant_turns") == "b"
        assert await second.fetchval("SELECT count(*) FROM material_sections") == 8
        assert "USING gin" in await second.fetchval(
            "SELECT indexdef FROM pg_indexes WHERE indexname = 'material_sections_search_idx'"
        )
        await first.execute(
            """
            CREATE ROLE material_reader LOGIN PASSWORD 'test-material-password';
            GRANT USAGE ON SCHEMA public TO material_reader;
            GRANT SELECT ON public.material_index, public.material_sections TO material_reader;
            """
        )
        limited = replace(
            settings,
            mcp_postgres_user="material_reader",
            mcp_postgres_password="test-material-password",
        )
        worker_settings = replace(
            settings,
            postgres_user=limited.mcp_postgres_user,
            postgres_password=limited.mcp_postgres_password,
        )
        async with await create_pool(worker_settings) as worker:
            with pytest.raises(asyncpg.InsufficientPrivilegeError):
                await worker.fetchval("SELECT user_text FROM assistant_turns")
            with pytest.raises(asyncpg.InsufficientPrivilegeError):
                await worker.execute("DELETE FROM material_sections")
        transport = server_parameters(limited)
        assert "MCP_REMINDER_WRITER" not in transport.env
        assert "BOT_TOKEN" not in transport.env and "LLM_API_KEY" not in transport.env
        client = MCPTools(transport)
        catalog = await client.catalog()
        assert MATERIALS_URI in {resource.uri for resource in catalog.resources}
        resource = await client.read_resource(MATERIALS_URI, access=KNOWLEDGE)
        assert MaterialCatalog.model_validate_json(json_resource(resource, MATERIALS_URI)) == (
            load_corpus().catalog
        )

        expectations = {
            "По учебным материалам объясни назначение МСП": ("mcp", "purpose"),
            "Найди в материалах определение контекстного окна": ("context-window", "definition"),
            "Какие правила в конспекте относятся к структурированному выводу?": (
                "structured-output",
                "contract",
            ),
            "Составь краткое объяснение идемпотентности по учебным документам": (
                "idempotency",
                "definition",
            ),
        }
        for question, expected in expectations.items():
            result = await search(client, question, 1)
            assert not result.is_error
            value = MaterialSearchResult.model_validate_json(json.dumps(result.structured_content))
            assert len(value.hits) == 1
            hit = value.hits[0]
            assert (hit.document_id, hit.section_id) == expected

        absent = await search(client, "астрофизика; DROP TABLE assistant_turns", 5)
        assert not absent.is_error and absent.structured_content["hits"] == []
        punctuation = await search(client, "!?...", 5)
        assert not punctuation.is_error and punctuation.structured_content["hits"] == []
        assert await second.fetchval("SELECT count(*) FROM assistant_turns") == 1


async def test_stale_index_refuses_search_and_reindexes_atomically(database):
    settings, *_ = database
    async with await create_pool(settings) as first, await create_pool(settings) as second:
        await Repository(first, settings).initialize()
        client = MCPTools(server_parameters(settings))
        await first.execute(
            "UPDATE material_index SET version = repeat('0', 64); DELETE FROM material_sections;"
        )
        stale = await search(client, "MCP")
        assert stale.is_error and stale.structured_content["code"] == "materials_unavailable"
        await asyncio.gather(
            Repository(first, settings).initialize(),
            Repository(second, settings).initialize(),
        )
        assert await first.fetchval("SELECT count(*) FROM material_sections") == 8
        result = await search(client, "MCP")
        assert not result.is_error
        assert result.structured_content["version"] == load_corpus().catalog.version
        assert result.structured_content["hits"][0]["document_id"] == "mcp"
