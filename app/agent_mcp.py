"""Доступ агента к каталогу и операциям чтения собственного MCP-сервера."""

import asyncio
import logging
import os
import sys
import time
from dataclasses import dataclass

import anyio
from jsonschema import Draft202012Validator
from jsonschema import ValidationError as SchemaValidationError
from mcp import ClientSession, StdioServerParameters, types
from mcp.client.stdio import stdio_client
from mcp.shared.exceptions import MCPError

from app.access_policy import (
    Access,
    Component,
    Intent,
    require_read,
    require_resource,
    require_tool,
)
from app.config import Settings
from app.mcp_client import Catalog, DiscoveryError, _discover, discover_stdio
from app.tool_contracts import ToolDataError
from app.tracing import span
from app.weather import ConfirmedPlace

AGENT_TOOLS = {"get_weather", "get_schedule", "add_reminder", "search_materials"}
MAX_TOOL_CALLS = 2
logger = logging.getLogger(__name__)


def server_parameters(settings: Settings) -> StdioServerParameters:
    return StdioServerParameters(
        command=sys.executable,
        args=["-m", "app.mcp_server"],
        env={
            "SCHEDULE_PATH": settings.schedule_path,
            "SCHEDULE_TIMEZONE": settings.schedule_timezone,
            "POSTGRES_HOST": settings.postgres_host,
            "POSTGRES_PORT": str(settings.postgres_port),
            "POSTGRES_DB": settings.postgres_db,
            "POSTGRES_USER": settings.mcp_postgres_user or settings.postgres_user,
            "POSTGRES_PASSWORD": settings.mcp_postgres_password or settings.postgres_password,
        },
    )


@dataclass(frozen=True)
class ReadCall:
    name: str
    arguments: dict
    selected_place: int | None = None
    schedule_zone: str | None = None
    confirmed_place: ConfirmedPlace | None = None

    def metadata(self, access: Access) -> dict | None:
        if (
            sum(
                item is not None
                for item in (self.schedule_zone, self.confirmed_place, self.selected_place)
            )
            > 1
        ):
            raise ToolDataError("invalid_arguments")
        if self.schedule_zone is not None:
            if self.name != "get_schedule" or access != Access(
                Component.SCHEDULE, Intent.DAILY_BRIEFING
            ):
                raise ToolDataError("access_denied")
            return {"itmo.schedule/timezone": self.schedule_zone}
        if self.confirmed_place is not None:
            if self.name != "get_weather" or access != Access(
                Component.LIFESTYLE, Intent.DAILY_BRIEFING
            ):
                raise ToolDataError("access_denied")
            return {"itmo.weather/confirmed": self.confirmed_place.model_dump()}
        if self.selected_place is not None:
            return {"itmo.weather/selection": self.selected_place}
        return None


class MCPTools:
    def __init__(self, server: StdioServerParameters, *, observation=None):
        self.observation = observation
        self.server = server
        self._catalog: Catalog | None = None
        self._expires = 0.0
        self._lock = asyncio.Lock()
        self._slots = asyncio.Semaphore(3)

    def _record(self, status):
        if self.observation:
            self.observation.record(status)

    async def catalog(self) -> Catalog:
        async with self._lock:
            if time.monotonic() >= self._expires:
                try:
                    self._catalog = await discover_stdio(self.server, timeout_seconds=5)
                    self._record("ok")
                    self._expires = time.monotonic() + 15
                except DiscoveryError as exc:
                    self._record("unavailable")
                    self._catalog = None
                    self._expires = time.monotonic() + 3
                    logger.warning("MCP discovery unavailable: %s", type(exc).__name__)
            if self._catalog is None:
                raise DiscoveryError("Каталог MCP недоступен.")
            return self._catalog

    async def read(
        self, calls: tuple[ReadCall, ...], *, access: Access
    ) -> tuple[types.CallToolResult, ...]:
        if not calls or len(calls) > MAX_TOOL_CALLS:
            raise ToolDataError("invalid_arguments")
        for call in calls:
            require_read(access, call.name)
            call.metadata(access)
        try:
            with anyio.fail_after(22):
                async with self._slots:
                    value = await self._read(calls, access)
                    self._record("ok")
                    return value
        except ToolDataError as exc:
            if exc.code in {"mcp_unavailable", "mcp_invalid_result"}:
                self._record("unavailable")
                self._expires = 0
            raise
        except (MCPError, TimeoutError, OSError, ValueError, RuntimeError, ExceptionGroup):
            self._record("unavailable")
            self._expires = 0
            logger.warning("MCP read unavailable")
            raise ToolDataError("mcp_unavailable") from None

    async def _read(
        self, calls: tuple[ReadCall, ...], access: Access
    ) -> tuple[types.CallToolResult, ...]:
        results = []
        failure = None
        with open(os.devnull, "w", encoding="utf-8") as stderr:  # noqa: ASYNC230
            async with stdio_client(self.server, errlog=stderr) as (read, write):
                async with ClientSession(read, write, read_timeout_seconds=18) as session:
                    catalog = await _discover(session)
                    available = {tool.name: tool for tool in catalog.tools}
                    try:
                        for call in calls:
                            require_tool(catalog, access, call.name)
                            Draft202012Validator(available[call.name].input_schema).validate(
                                call.arguments
                            )
                        for call in calls:
                            meta = call.metadata(access)
                            with span("mcp", "call_tool", tool=call.name) as observation:
                                result = await session.call_tool(
                                    call.name, call.arguments, meta=meta
                                )
                                if (
                                    not isinstance(result, types.CallToolResult)
                                    or result.result_type != "complete"
                                ):
                                    raise ToolDataError("mcp_invalid_result")
                                try:
                                    Draft202012Validator(
                                        available[call.name].output_schema
                                    ).validate(result.structured_content)
                                except SchemaValidationError:
                                    raise ToolDataError("mcp_invalid_result") from None
                                if result.is_error:
                                    observation.fail(
                                        result.structured_content.get("code", "internal")
                                    )
                            results.append(result)
                    except SchemaValidationError:
                        failure = ToolDataError("invalid_arguments")
                    except ToolDataError as exc:
                        failure = exc
        if failure is not None:
            raise failure
        return tuple(results)

    async def read_resource(self, uri: str, *, access: Access) -> types.ReadResourceResult:
        require_resource(access, uri)
        try:
            with anyio.fail_after(10):
                async with self._slots:
                    value = await self._read_resource(uri, access)
                    self._record("ok")
                    return value
        except ToolDataError as exc:
            if exc.code in {"mcp_unavailable", "mcp_invalid_result"}:
                self._record("unavailable")
                self._expires = 0
            raise
        except (MCPError, TimeoutError, OSError, ValueError, RuntimeError, ExceptionGroup):
            self._record("unavailable")
            self._expires = 0
            raise ToolDataError("mcp_unavailable") from None

    async def _read_resource(self, uri: str, access: Access) -> types.ReadResourceResult:
        failure = None
        result = None
        with open(os.devnull, "w", encoding="utf-8") as stderr:  # noqa: ASYNC230
            async with stdio_client(self.server, errlog=stderr) as (read, write):
                async with ClientSession(read, write) as session:
                    catalog = await _discover(session)
                    try:
                        require_resource(access, uri, catalog)
                    except ToolDataError as exc:
                        failure = exc
                    else:
                        with span("mcp", "read_resource") as observation:
                            try:
                                result = await session.read_resource(uri)
                            except MCPError as exc:
                                data = exc.data
                                if (
                                    isinstance(data, dict)
                                    and data.get("code") == "materials_invalid_data"
                                ):
                                    failure = ToolDataError("materials_invalid_data")
                                else:
                                    failure = ToolDataError("mcp_unavailable")
                                observation.fail(failure.code)
        if failure is not None:
            raise failure
        if (
            not isinstance(result, types.ReadResourceResult)
            or result.result_type != "complete"
            or not result.contents
            or any(item.uri != uri for item in result.contents)
        ):
            raise ToolDataError("mcp_invalid_result")
        return result
