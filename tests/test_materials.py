import re
import shutil
from pathlib import Path
from unittest.mock import AsyncMock

import pytest
from pydantic import ValidationError

from app import materials
from app.materials import MaterialQuery, load_corpus, query_terms, search_materials
from app.tool_contracts import ToolDataError


def test_catalog_is_bounded_and_every_reference_matches_source_lines():
    corpus = load_corpus()
    assert load_corpus() is corpus
    assert len(corpus.catalog.documents) == 4
    assert len(corpus.catalog.model_dump_json().encode()) <= materials.MAX_CATALOG_BYTES
    assert {doc.document_id for doc in corpus.catalog.documents} == set(materials.DOCUMENT_IDS)
    for reference in corpus.references:
        match = re.fullmatch(r".*/([a-z-]+)\.md#L(\d+)-L(\d+)", reference.source)
        name, start, end = match.groups()
        assert name == reference.document_id
        path = materials.CORPUS_DIRECTORY / f"{name}.md"
        lines = path.read_text().splitlines()[int(start) - 1 : int(end)]
        assert lines[0] == f"## {reference.title}"
        assert " ".join(" ".join(lines[1:]).split()) == reference.excerpt


@pytest.mark.parametrize(
    "content",
    [
        None,
        b"\xff",
        b" " * (materials.MAX_MARKDOWN_BYTES + 1),
        b"# A\n<!-- section: test -->\n## Invalid\n",
        b"# A\n<!-- section: test -->\n## One\nA\n<!-- section: test -->\n## Two\nB\n",
    ],
)
def test_corpus_failure_does_not_expose_paths(monkeypatch, tmp_path, content):
    with monkeypatch.context() as patch:
        patch.setattr(materials, "CORPUS_DIRECTORY", tmp_path)
        patch.setattr(materials, "DOCUMENT_IDS", ("sample",))
        if content is not None:
            (tmp_path / "sample.md").write_bytes(content)
        load_corpus.cache_clear()
        try:
            with pytest.raises(ToolDataError) as error:
                load_corpus()
            assert error.value.code == "materials_invalid_data"
            assert str(tmp_path) not in str(error.value)
        finally:
            load_corpus.cache_clear()


def test_corpus_change_advances_version_when_loading_new_package(tmp_path, monkeypatch):
    original = load_corpus().catalog.version
    shutil.copytree(materials.CORPUS_DIRECTORY, tmp_path, dirs_exist_ok=True)
    file = tmp_path / "mcp.md"
    file.write_text(file.read_text() + "\nКлиент валидирует результат.\n")
    monkeypatch.setattr(materials, "CORPUS_DIRECTORY", Path(tmp_path))
    load_corpus.cache_clear()
    try:
        assert load_corpus().catalog.version != original
    finally:
        load_corpus.cache_clear()


@pytest.mark.parametrize(
    "args",
    [
        {"query": " "},
        {"query": ""},
        {"query": "x" * 4097},
        {"query": "тема", "limit": 0},
        {"query": "тема", "limit": 6},
        {"query": "тема", "limit": True},
        {"query": "тема", "limit": "1"},
        {"query": "тема", "path": "/private/file"},
    ],
)
def test_material_query_rejects_bad_types_bounds_and_file_arguments(args):
    with pytest.raises(ValidationError):
        MaterialQuery.model_validate(args)


def test_query_normalization_and_max_length():
    assert query_terms("По учебным материалам, МСП, ＭＣＰ и ёлки.") == (
        "по",
        "учебным",
        "материалам",
        "мсп",
        "mcp",
        "елки",
    )
    assert query_terms("!!!") == ()
    assert len(MaterialQuery(query="т" * 4096, limit=1).query) == 4096


async def test_db_failure_does_not_expose_database_details(monkeypatch):
    monkeypatch.setattr(materials, "create_pool", AsyncMock(side_effect=TimeoutError("secret")))
    with pytest.raises(ToolDataError) as error:
        await search_materials(object(), MaterialQuery(query="MCP"))
    assert error.value.code == "materials_unavailable"
    assert "secret" not in str(error.value)
