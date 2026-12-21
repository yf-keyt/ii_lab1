import json
from unittest.mock import AsyncMock

import pytest
from mcp import types

from app.access_policy import Access, Component, Intent
from app.agent_mcp import MCPTools, ReadCall
from app.config import Settings
from app.formatting import render_answer
from app.llm import Completion, LLMClient, LLMError, ToolCall, ToolCallCompletion
from app.materials import MATERIALS_URI, SEARCH_TOOL, load_corpus
from app.mcp_client import Catalog
from app.mcp_server import MATERIALS_RESOURCE, TOOLS
from app.specialists import MATERIALS_NOT_FOUND, KnowledgeSpecialist
from app.tool_contracts import ToolDataError

KNOWLEDGE = Access(Component.KNOWLEDGE, Intent.USER_QUERY)
QUESTION = "По учебным материалам объясни назначение MCP."


def catalog_result(*, uri=MATERIALS_URI, mime="application/json", text=None):
    return types.ReadResourceResult(
        contents=[
            types.TextResourceContents(
                uri=uri,
                mimeType=mime,
                text=text if text is not None else load_corpus().catalog.model_dump_json(),
            )
        ]
    )


def answer(arguments, name=SEARCH_TOOL):
    return ToolCallCompletion((ToolCall("id", name, arguments),), None, {})


def results(hits, *, version=None, is_error=False):
    return (
        types.CallToolResult(
            content=[],
            structuredContent={
                "status": "ok",
                "version": version or load_corpus().catalog.version,
                "hits": [hit.model_dump() for hit in hits],
            },
            isError=is_error,
        ),
    )


@pytest.fixture
def specialist():
    mcp = AsyncMock(spec=MCPTools)
    mcp.catalog.return_value = Catalog(TOOLS, (MATERIALS_RESOURCE,))
    mcp.read_resource.return_value = catalog_result()
    model = AsyncMock(spec=LLMClient)
    model.settings = Settings(bot_token="synthetic", postgres_password="fake")
    model.complete_with_tools.return_value = answer({"query": "назначение MCP", "limit": 1})
    return KnowledgeSpecialist(mcp, model)


async def test_catalog_is_seen_by_model_and_only_exact_corpus_source_is_shown(specialist):
    hit = next(
        item
        for item in load_corpus().references
        if (item.document_id, item.section_id) == ("mcp", "purpose")
    )
    specialist.mcp.read.return_value = results((hit,))
    reply = await specialist.run(QUESTION, KNOWLEDGE)
    specialist.mcp.read_resource.assert_awaited_once_with(MATERIALS_URI, access=KNOWLEDGE)
    specialist.mcp.read.assert_awaited_once_with(
        (ReadCall(SEARCH_TOOL, {"query": "назначение MCP", "limit": 1}),), access=KNOWLEDGE
    )
    passed = specialist.model.complete_with_tools.call_args
    assert json.loads(passed.args[0][1]["content"]) == load_corpus().catalog.model_dump(mode="json")
    assert {tool.name for tool in passed.args[2]} == {SEARCH_TOOL}
    assert passed.kwargs["force_tool"] == SEARCH_TOOL
    assert reply.facts.references == (hit,)
    shown = render_answer(reply.text, markdown=reply.markdown)
    assert shown[0].text.startswith(hit.excerpt)
    assert [entity.url for part in shown for entity in part.entities] == [hit.source]
    assert reply.executed == (SEARCH_TOOL,)
    assert QUESTION not in reply.decision.arguments


@pytest.mark.parametrize(
    "completion",
    [
        answer({"query": "MCP", "path": "file:///secret"}),
        answer({"query": "MCP", "limit": 6}),
        answer({"query": "MCP"}, "add_reminder"),
        Completion("Несуществующее объяснение", {}, "stop"),
        LLMError("unavailable"),
    ],
)
async def test_invalid_model_query_falls_back_to_original_search(specialist, completion):
    specialist.model.complete_with_tools.side_effect = [completion]
    specialist.mcp.read.return_value = results(())
    reply = await specialist.run(QUESTION, KNOWLEDGE)
    specialist.mcp.read.assert_awaited_once_with(
        (ReadCall(SEARCH_TOOL, {"query": QUESTION, "limit": 3}),), access=KNOWLEDGE
    )
    assert reply.decision.reason == MATERIALS_NOT_FOUND
    assert "нет ответа" in reply.text
    assert reply.facts.kind == "empty"


@pytest.mark.parametrize(
    "payload",
    [
        catalog_result(uri="materials://private"),
        catalog_result(mime="text/plain"),
        catalog_result(text="{}"),
        catalog_result(text="a" * 16_385),
        catalog_result(
            text=load_corpus().catalog.model_copy(update={"version": "0" * 64}).model_dump_json()
        ),
        types.ReadResourceResult(contents=[]),
    ],
)
async def test_invalid_catalog_prevents_model_and_search(specialist, payload):
    specialist.mcp.read_resource.return_value = payload
    reply = await specialist.run(QUESTION, KNOWLEDGE)
    assert reply.decision.reason == "mcp_invalid_result"
    specialist.model.complete_with_tools.assert_not_awaited()
    specialist.mcp.read.assert_not_awaited()


@pytest.mark.parametrize(
    "scope,published,reason",
    [
        (Access(Component.LIFESTYLE, Intent.USER_QUERY), True, "access_denied"),
        (Access(Component.KNOWLEDGE, Intent.CONFIRMED_REMINDER), True, "access_denied"),
        (KNOWLEDGE, False, "mcp_unavailable"),
    ],
)
async def test_wrong_role_or_missing_tool_cannot_use_materials(
    specialist, scope, published, reason
):
    if not published:
        specialist.mcp.catalog.return_value = Catalog(TOOLS[:-1], ())
    reply = await specialist.run(QUESTION, scope)
    assert reply.decision.reason == reason
    if published:
        specialist.mcp.catalog.assert_not_awaited()
    specialist.mcp.read_resource.assert_not_awaited()
    specialist.mcp.read.assert_not_awaited()


@pytest.mark.parametrize(
    "result",
    [
        results((), version="0" * 64),
        results((), is_error=True),
        results(load_corpus().references[:2]),
        results(
            (load_corpus().references[0].model_copy(update={"source": "https://example.com"}),)
        ),
        results((load_corpus().references[0].model_copy(update={"excerpt": "поддельная цитата"}),)),
        (),
    ],
)
async def test_rejects_tampered_hits_versions_errors_and_limits(specialist, result):
    specialist.mcp.read.return_value = result
    reply = await specialist.run(QUESTION, KNOWLEDGE)
    assert reply.decision.reason == "mcp_invalid_result"
    assert reply.facts.kind == "empty"
    assert not reply.markdown and "example.com" not in reply.text


async def test_resource_and_index_failures_are_distinct_from_no_hits(specialist):
    specialist.mcp.read_resource.side_effect = ToolDataError("mcp_unavailable")
    unavailable = await specialist.run(QUESTION, KNOWLEDGE)
    assert unavailable.decision.reason == "mcp_unavailable"
    specialist.model.complete_with_tools.assert_not_awaited()
    specialist.mcp.read_resource.side_effect = None
    specialist.mcp.read.return_value = (
        types.CallToolResult(
            content=[],
            structuredContent={
                "status": "error",
                "code": "materials_unavailable",
                "message": "secret",
            },
            isError=True,
        ),
    )
    index_error = await specialist.run(QUESTION, KNOWLEDGE)
    assert index_error.decision.reason == "materials_unavailable"
    assert "secret" not in index_error.text


async def test_search_permits_a_model_paraphrase_but_never_fabricates_a_source(specialist):
    specialist.model.structured_arguments.return_value = {"same_topic": True}
    specialist.model.complete_with_tools.return_value = answer({"query": "идемпотентность"})
    specialist.mcp.read.return_value = results(())
    reply = await specialist.run("Как в материалах описан безопасный повтор операции?", KNOWLEDGE)
    specialist.mcp.read.assert_awaited_once_with(
        (ReadCall(SEARCH_TOOL, {"query": "идемпотентность", "limit": 3}),), access=KNOWLEDGE
    )
    assert reply.decision.reason == MATERIALS_NOT_FOUND


@pytest.mark.parametrize(
    "review", [{"same_topic": False}, {"same_topic": "yes"}, LLMError("quota"), TimeoutError()]
)
async def test_unrelated_or_unverified_topic_uses_original_search(specialist, review):
    specialist.model.complete_with_tools.return_value = answer({"query": "идемпотентность"})
    specialist.model.structured_arguments.side_effect = [review]
    specialist.mcp.read.return_value = results(())
    await specialist.run(QUESTION, KNOWLEDGE)
    specialist.mcp.read.assert_awaited_once_with(
        (ReadCall(SEARCH_TOOL, {"query": QUESTION, "limit": 3}),), access=KNOWLEDGE
    )


async def test_expanded_acronym_comes_from_model_only(specialist):
    specialist.model.complete_with_tools.return_value = answer({"query": "назначение MCP"})
    specialist.model.structured_arguments.return_value = {"same_topic": True}
    specialist.mcp.read.return_value = results(())
    await specialist.run("По учебным материалам объясни назначение МСП.", KNOWLEDGE)
    specialist.mcp.read.assert_awaited_once_with(
        (ReadCall(SEARCH_TOOL, {"query": "назначение MCP", "limit": 3}),), access=KNOWLEDGE
    )
    specialist.model.structured_arguments.assert_awaited_once()
