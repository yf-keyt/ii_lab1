"""Обнаружение возможностей доверенного локального MCP-сервера через stdio."""

import argparse
import asyncio
import json
import logging
import math
import os
from collections.abc import AsyncIterator, Awaitable, Callable, Hashable
from dataclasses import dataclass

import anyio
from jsonschema import Draft202012Validator, SchemaError
from mcp import ClientSession, StdioServerParameters, types
from mcp.client.stdio import stdio_client
from mcp.shared.exceptions import MCPError
from pydantic import ValidationError

from app.llm import FunctionTool
from app.tracing import span

MAX_CATALOG_PAGES = 16
MAX_CATALOG_ITEMS = 256


class DiscoveryError(RuntimeError):
    """Сообщение для оператора без stderr и ответа дочернего процесса."""


@dataclass(frozen=True)
class Catalog:
    tools: tuple[types.Tool, ...]
    resources: tuple[types.Resource, ...]

    def function_tools(self, allowed: set[str]) -> tuple[FunctionTool, ...]:
        """Return only the intersection of server capabilities and application policy."""
        return tuple(
            FunctionTool(tool.name, tool.description or "", tool.input_schema)
            for tool in self.tools
            if tool.name in allowed
        )


async def _pages[Page: (types.ListToolsResult, types.ListResourcesResult)](
    request: Callable[..., Awaitable[Page]],
) -> AsyncIterator[Page]:
    cursors: set[str] = set()
    params = None
    for _ in range(MAX_CATALOG_PAGES):
        page = await request(params=params)
        if page.result_type != "complete":
            raise ValueError("Incomplete catalog")
        yield page
        cursor = page.next_cursor
        if cursor is None:
            return
        if not cursor or cursor in cursors:
            raise ValueError("Invalid catalog cursor")
        cursors.add(cursor)
        params = types.PaginatedRequestParams(cursor=cursor)
    raise ValueError("Catalog pagination limit reached")


def _add_page[Item](
    catalog: dict[Hashable, Item],
    items: list[Item],
    key: Callable[[Item], Hashable],
) -> None:
    if len(catalog) + len(items) > MAX_CATALOG_ITEMS:
        raise ValueError("Too many catalog entries")
    for item in items:
        identity = key(item)
        if not identity or identity in catalog:
            raise ValueError("Invalid or duplicate catalog entry")
        catalog[identity] = item


async def _discover(session: ClientSession) -> Catalog:
    with span("mcp", "discover"):
        return await _read_catalog(session)


async def _read_catalog(session: ClientSession) -> Catalog:
    info = await session.initialize()
    tools: dict[Hashable, types.Tool] = {}
    resources: dict[Hashable, types.Resource] = {}
    if info.capabilities.tools is not None:
        async for page in _pages(session.list_tools):
            _add_page(tools, page.tools, lambda tool: tool.name)
    if info.capabilities.resources is not None:
        async for page in _pages(session.list_resources):
            _add_page(resources, page.resources, lambda resource: resource.uri)
    for tool in tools.values():
        Draft202012Validator.check_schema(tool.input_schema)
        if tool.output_schema is None:
            raise ValueError("Missing output schema")
        Draft202012Validator.check_schema(tool.output_schema)
    return Catalog(tuple(tools.values()), tuple(resources.values()))


async def discover_stdio(server: StdioServerParameters, *, timeout_seconds: float = 10) -> Catalog:
    """Open one session, discover the full catalog, and reap the child on exit."""
    if not math.isfinite(timeout_seconds) or timeout_seconds <= 0:
        raise ValueError("Discovery timeout must be positive and finite")
    failure = None
    try:
        # Child stderr can contain provider diagnostics or sensitive configuration.
        with open(os.devnull, "w", encoding="utf-8") as stderr:  # noqa: ASYNC230
            async with stdio_client(server, errlog=stderr) as (read, write):
                async with ClientSession(read, write) as session:
                    try:
                        with anyio.fail_after(timeout_seconds):
                            return await _discover(session)
                    except TimeoutError:
                        failure = "Истекло время обнаружения возможностей MCP."
                    except (ValueError, SchemaError, ValidationError):
                        failure = "Сервер вернул некорректный каталог MCP."
                    except (MCPError, RuntimeError):
                        failure = (
                            "Сервер MCP недоступен или не поддерживает согласованный протокол."
                        )
    except (OSError, ValueError, ExceptionGroup):
        failure = "Не удалось открыть или завершить stdio-сессию MCP."
    raise DiscoveryError(failure)


def main() -> int:
    parser = argparse.ArgumentParser(description="Обнаружение каталога локального MCP-сервера")
    parser.add_argument("command", nargs=argparse.REMAINDER, help="исполняемый файл и аргументы")
    args = parser.parse_args()
    command = args.command
    if command[:1] == ["--"]:
        command = command[1:]
    if not command:
        parser.error("укажите команду запуска доверенного MCP-сервера")
    # SDK tracebacks may quote raw JSON from stdout. The CLI reports controlled errors.
    logging.getLogger("mcp").setLevel(logging.CRITICAL + 1)
    try:
        result = asyncio.run(
            discover_stdio(StdioServerParameters(command=command[0], args=command[1:]))
        )
    except DiscoveryError as exc:
        parser.exit(1, f"{exc}\n")
    print(
        json.dumps(
            {
                "tools": [
                    {
                        "name": item.name,
                        "inputSchema": item.input_schema,
                        "outputSchema": item.output_schema,
                    }
                    for item in result.tools
                ],
                "resources": [item.uri for item in result.resources],
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
