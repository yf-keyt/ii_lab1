"""Локальный корпус, проверяемые цитаты и полнотекстовый индекс PostgreSQL."""

import re
import unicodedata
from dataclasses import dataclass
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
from typing import Annotated, Literal

import asyncpg
from pydantic import Field, StringConstraints, model_validator

from app.config import ReminderDatabase
from app.db import create_pool
from app.tool_contracts import ToolDataError, ToolModel

MATERIALS_URI = "materials://catalog"
SEARCH_TOOL = "search_materials"
SOURCE_ROOT = "https://github.com/yf-keyt/ii_lab1/blob/lab3"
DOCUMENT_IDS = ("context-window", "idempotency", "mcp", "structured-output")
CORPUS_DIRECTORY = Path(__file__).with_name("data") / "materials"
MAX_MARKDOWN_BYTES = 16_384
MAX_CATALOG_BYTES = 16_384
MAX_HITS = 5
MAX_QUERY_TERMS = 24
MATERIAL_INDEX_SCHEMA = 6
_MARKER = re.compile(r"<!-- section: ([a-z0-9-]+) -->")
_WORD = re.compile(r"[^\W_]+")
_QUERY_FILLER = frozenset(
    """
    а в из на о об по для под про у и или не это что такое как какие какой зачем почему мне
    материал материалам материалов материалах материалы учебные учебным учебных
    документам документы конспект
    конспекте объясни объяснение расскажи найди поиск показать покажи составь кратко стоит куда
    """.split()
)

Identifier = Annotated[str, StringConstraints(pattern=r"^[a-z0-9]+(?:-[a-z0-9]+)*$", max_length=64)]
Version = Annotated[str, StringConstraints(pattern=r"^[0-9a-f]{64}$")]
Title = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=120)]


class MaterialQuery(ToolModel):
    query: Annotated[
        str, StringConstraints(strip_whitespace=True, min_length=1, max_length=4096)
    ] = Field(description="Ключевые слова из вопроса пользователя")
    limit: int = Field(default=3, ge=1, le=MAX_HITS)


class MaterialSection(ToolModel, frozen=True):
    section_id: Identifier
    title: Title
    first_line: int = Field(ge=1, le=10000)
    last_line: int = Field(ge=1, le=10000)

    @model_validator(mode="after")
    def check_range(self) -> "MaterialSection":
        if self.first_line > self.last_line:
            raise ValueError("Invalid source line range")
        return self


class MaterialDocument(ToolModel, frozen=True):
    document_id: Identifier
    title: Title
    sections: tuple[MaterialSection, ...] = Field(min_length=1, max_length=6)


class MaterialCatalog(ToolModel, frozen=True):
    version: Version
    documents: tuple[MaterialDocument, ...] = Field(min_length=1, max_length=12)


class MaterialReference(ToolModel, frozen=True):
    document_id: Identifier
    section_id: Identifier
    title: Title
    excerpt: str = Field(min_length=1, max_length=700)
    source: str = Field(min_length=1, max_length=220)


class MaterialSearchResult(ToolModel, frozen=True):
    status: Literal["ok"] = "ok"
    version: Version
    hits: tuple[MaterialReference, ...] = Field(max_length=MAX_HITS)


@dataclass(frozen=True)
class Corpus:
    catalog: MaterialCatalog
    references: tuple[MaterialReference, ...]


def query_terms(value: str) -> tuple[str, ...]:
    normalized = unicodedata.normalize("NFKC", value).casefold().replace("ё", "е")
    aliases = {"мсп": "mcp", "эмсипи": "mcp"}
    words = (aliases.get(word, word) for word in _WORD.findall(normalized))
    return tuple(
        dict.fromkeys(word for word in words if 2 <= len(word) <= 64 and word not in _QUERY_FILLER)
    )


def _read_document(
    path: Path, document_id: str
) -> tuple[MaterialDocument, list[MaterialReference], str]:
    with path.open("rb") as file:
        raw = file.read(MAX_MARKDOWN_BYTES + 1)
    if len(raw) > MAX_MARKDOWN_BYTES:
        raise ValueError("Material file too large")
    text = raw.decode("utf-8").replace("\r\n", "\n")
    lines = text.splitlines()
    markers = [
        (index, match[1]) for index, line in enumerate(lines) if (match := _MARKER.fullmatch(line))
    ]
    if not lines or not lines[0].startswith("# ") or not markers:
        raise ValueError("Expected heading and section markers")
    sections, references = [], []
    seen = set()
    for (index, section_id), end in zip(
        markers, [line for line, _ in markers[1:]] + [len(lines)], strict=True
    ):
        if section_id in seen or index + 2 >= end or not lines[index + 1].startswith("## "):
            raise ValueError("Invalid section")
        seen.add(section_id)
        body = lines[index + 2 : end]
        while body and not body[-1].strip():
            body.pop()
        section = MaterialSection(
            section_id=section_id,
            title=lines[index + 1][3:],
            first_line=index + 2,
            last_line=index + 2 + len(body),
        )
        sections.append(section)
        references.append(
            MaterialReference(
                document_id=document_id,
                section_id=section_id,
                title=section.title,
                excerpt=" ".join(" ".join(body).split()),
                source=(
                    f"{SOURCE_ROOT}/app/data/materials/{document_id}.md"
                    f"#L{section.first_line}-L{section.last_line}"
                ),
            )
        )
    return (
        MaterialDocument(document_id=document_id, title=lines[0][2:], sections=tuple(sections)),
        references,
        text,
    )


@lru_cache(maxsize=1)
def load_corpus() -> Corpus:
    documents, references = [], []
    digest = sha256(b"lab3-material-index-v1\0")
    try:
        for document_id in DOCUMENT_IDS:
            document, fragments, text = _read_document(
                CORPUS_DIRECTORY / f"{document_id}.md", document_id
            )
            digest.update(document_id.encode() + b"\0" + text.encode() + b"\0")
            documents.append(document)
            references.extend(fragments)
        catalog = MaterialCatalog(version=digest.hexdigest(), documents=tuple(documents))
    except (OSError, ValueError):
        raise ToolDataError("materials_invalid_data") from None
    return Corpus(catalog, tuple(references))


async def sync_material_index(connection: asyncpg.Connection) -> None:
    # Caller holds the migration lock and transaction.
    corpus = load_corpus()
    version = corpus.catalog.version
    if (
        await connection.fetchval("SELECT version FROM public.material_index WHERE singleton")
        == version
    ):
        return
    await connection.execute("DELETE FROM public.material_sections")
    await connection.executemany(
        """
        INSERT INTO public.material_sections (document_id, section_id, search_vector)
        VALUES ($1, $2,
                setweight(to_tsvector('pg_catalog.russian', $3), 'A')
                || setweight(to_tsvector('pg_catalog.russian', $4), 'B'))
        """,
        [
            (
                reference.document_id,
                reference.section_id,
                " ".join(query_terms(reference.title)),
                " ".join(query_terms(reference.excerpt)),
            )
            for reference in corpus.references
        ],
    )
    await connection.execute(
        """
        INSERT INTO public.material_index (version) VALUES ($1)
        ON CONFLICT (singleton) DO UPDATE SET version = excluded.version
        """,
        version,
    )


async def _search(
    connection: asyncpg.Connection, corpus: Corpus, query: MaterialQuery
) -> MaterialSearchResult:
    rows = await connection.fetch(
        """
        WITH words AS (
            SELECT plainto_tsquery('pg_catalog.russian', word) AS term
            FROM unnest($1::text[]) AS word
        ), query AS (
            SELECT string_agg(DISTINCT term::text, ' | ')::tsquery AS terms
            FROM words WHERE numnode(term) > 0
        )
        SELECT matches.document_id, matches.section_id, matches.rank
        FROM public.material_index AS state
        CROSS JOIN query
        LEFT JOIN LATERAL (
            SELECT s.document_id, s.section_id, ts_rank_cd(s.search_vector, query.terms) AS rank
            FROM public.material_sections AS s
            WHERE s.search_vector @@ query.terms
            ORDER BY rank DESC, s.document_id COLLATE "C", s.section_id COLLATE "C"
            LIMIT $2
        ) AS matches ON true
        WHERE state.singleton AND state.version = $3
        ORDER BY matches.rank DESC, matches.document_id COLLATE "C", matches.section_id COLLATE "C"
        """,
        query_terms(query.query)[:MAX_QUERY_TERMS],
        query.limit,
        corpus.catalog.version,
    )
    if not rows:
        raise ToolDataError("materials_unavailable")
    references = {
        (reference.document_id, reference.section_id): reference for reference in corpus.references
    }
    try:
        hits = tuple(
            references[row["document_id"], row["section_id"]]
            for row in rows
            if row["document_id"] is not None
        )
    except KeyError:
        raise ToolDataError("materials_invalid_data") from None
    return MaterialSearchResult(version=corpus.catalog.version, hits=hits)


async def search_materials(
    database: ReminderDatabase | None, query: MaterialQuery
) -> MaterialSearchResult:
    if database is None:
        raise ToolDataError("materials_unavailable")
    corpus = load_corpus()
    try:
        async with await create_pool(database) as pool:
            async with pool.acquire() as connection, connection.transaction(readonly=True):
                return await _search(connection, corpus, query)
    except (asyncpg.PostgresError, OSError, TimeoutError):
        raise ToolDataError("materials_unavailable") from None
