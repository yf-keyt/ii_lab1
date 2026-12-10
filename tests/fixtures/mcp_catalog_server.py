"""Дочерний сервер для проверки реального wire-протокола и пагинации."""

import asyncio
import os
import sys

from mcp import types
from mcp.server import Server
from mcp.server.stdio import stdio_server

SCHEMA = {"type": "object", "properties": {}, "additionalProperties": False}


async def main(mode: str) -> None:
    if mode == "noisy":
        print("not JSON")
        return

    async def list_tools(_, params):
        if mode == "crash":
            os._exit(5)
        if os.getenv("ITMO_TEST_BOT_TOKEN") is not None:
            raise RuntimeError("Unexpected environment inheritance")
        cursor = params.cursor if params else None
        relevant = {
            "first": ("get_weather",),
            "second": ("get_schedule", "add_reminder"),
        }
        names = relevant["first" if cursor is None else "second"]
        if mode == "duplicate" and cursor:
            names = ("get_weather",)
        schema = (
            {"type": "object", "properties": {"city": {"type": "bogus"}}}
            if mode == "invalid_schema"
            else SCHEMA
        )
        return types.ListToolsResult(
            tools=[
                types.Tool(
                    name=name,
                    description="Fixture tool",
                    inputSchema=schema,
                    outputSchema=None if mode == "no_output" else SCHEMA,
                )
                for name in names
            ],
            nextCursor="next" if cursor is None or mode == "loop" else None,
        )

    async def list_resources(_, params):
        if params is None or params.cursor is None:
            return types.ListResourcesResult(resources=[], nextCursor="week")
        if params.cursor != "week":
            raise ValueError("Unexpected cursor")
        return types.ListResourcesResult(
            resources=[types.Resource(name="Неделя", uri="schedule://current-week")]
        )

    server = Server("test-catalog", on_list_tools=list_tools, on_list_resources=list_resources)
    async with stdio_server() as (read, write):
        await server.run(read, write, server.create_initialization_options())


asyncio.run(main(sys.argv[1] if len(sys.argv) > 1 else "healthy"))
