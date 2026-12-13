"""Собственный stdio MCP-сервер инструментов чтения."""

import asyncio
import os
import sys
from datetime import date
from typing import Annotated

from aiohttp import ClientSession
from mcp import types
from mcp.server import Server
from mcp.server.stdio import stdio_server
from mcp.shared.exceptions import MCPError
from pydantic import Field, TypeAdapter, ValidationError

from app.config import ConfigError, ReminderDatabase, ScheduleSettings
from app.db import create_pool
from app.materials import (
    MATERIALS_URI,
    SEARCH_TOOL,
    MaterialQuery,
    MaterialSearchResult,
    load_corpus,
    search_materials,
)
from app.reminder_time import ReminderQuery, ReminderReceipt, zone_for
from app.reminders import ReminderWriter
from app.schedule import WEEK_URI, DailySchedule, LocalDaySchedule, Schedule, ScheduleQuery
from app.tool_contracts import ERROR_MESSAGES, ToolDataError, ToolFailure, ToolModel
from app.weather import (
    AmbiguousCity,
    CityNotFound,
    ConfirmedPlace,
    Weather,
    WeatherCurrent,
    WeatherQuery,
)

RESOURCE_NOT_FOUND = -32002

WEATHER_OUTPUT = TypeAdapter(
    Annotated[
        WeatherCurrent | CityNotFound | AmbiguousCity | ToolFailure, Field(discriminator="status")
    ]
)
SCHEDULE_OUTPUT = TypeAdapter(
    Annotated[DailySchedule | LocalDaySchedule | ToolFailure, Field(discriminator="status")]
)
REMINDER_OUTPUT = TypeAdapter(
    Annotated[ReminderReceipt | ToolFailure, Field(discriminator="status")]
)
MATERIALS_OUTPUT = TypeAdapter(
    Annotated[MaterialSearchResult | ToolFailure, Field(discriminator="status")]
)

TOOLS = (
    types.Tool(
        name="get_weather",
        description=(
            "Текущая погода Open-Meteo. Город можно уточнить страной и регионом через запятую."
        ),
        inputSchema=WeatherQuery.model_json_schema(),
        outputSchema={"type": "object", **WEATHER_OUTPUT.json_schema()},
        annotations=types.ToolAnnotations(readOnlyHint=True, openWorldHint=True),
    ),
    types.Tool(
        name="get_schedule",
        description="Расписание занятий на указанную дату YYYY-MM-DD.",
        inputSchema=ScheduleQuery.model_json_schema(),
        outputSchema={"type": "object", **SCHEDULE_OUTPUT.json_schema()},
        annotations=types.ToolAnnotations(readOnlyHint=True, openWorldHint=False),
    ),
    types.Tool(
        name="add_reminder",
        description="Сохранить напоминание после явного подтверждения в Telegram.",
        inputSchema=ReminderQuery.model_json_schema(),
        outputSchema={"type": "object", **REMINDER_OUTPUT.json_schema()},
        annotations=types.ToolAnnotations(
            readOnlyHint=False, idempotentHint=True, openWorldHint=False
        ),
    ),
    types.Tool(
        name=SEARCH_TOOL,
        description="Найти разделы в локальных учебных материалах.",
        inputSchema=MaterialQuery.model_json_schema(),
        outputSchema={"type": "object", **MATERIALS_OUTPUT.json_schema()},
        annotations=types.ToolAnnotations(readOnlyHint=True, openWorldHint=False),
    ),
)
WEEK_RESOURCE = types.Resource(
    name="Расписание на текущую неделю",
    description="Семь календарных дней, с понедельника по воскресенье в зоне расписания.",
    uri=WEEK_URI,
    mimeType="application/json",
)
MATERIALS_RESOURCE = types.Resource(
    name="Каталог учебных материалов",
    description="Версия корпуса, документы и диапазоны строк разделов.",
    uri=MATERIALS_URI,
    mimeType="application/json",
)


def _result(value: ToolModel) -> types.CallToolResult:
    if isinstance(value, ToolFailure):
        return types.CallToolResult(
            content=[types.TextContent(type="text", text=value.message)],
            structuredContent=value.model_dump(mode="json"),
            isError=True,
        )
    return types.CallToolResult(content=[], structuredContent=value.model_dump(mode="json"))


def create_server(
    weather: Weather,
    schedule: Schedule,
    writer: ReminderWriter | None,
    database: ReminderDatabase | None = None,
) -> Server:
    async def list_tools(_, __):
        return types.ListToolsResult(tools=list(TOOLS))

    async def call_tool(_, params: types.CallToolRequestParams):
        try:
            if params.name == "get_weather":
                meta = params.meta or {}
                query = WeatherQuery.model_validate(params.arguments)
                selected_id = meta.get("itmo.weather/selection")
                place = meta.get("itmo.weather/confirmed")
                if selected_id is not None and (type(selected_id) is not int or selected_id <= 0):
                    raise ToolDataError("invalid_arguments")
                if place is not None:
                    if selected_id is not None:
                        raise ToolDataError("invalid_arguments")
                    result = await weather.for_confirmed(ConfirmedPlace.model_validate(place))
                else:
                    result = await weather.for_city(query, selected_id=selected_id)
            elif params.name == "get_schedule":
                day = ScheduleQuery.model_validate(params.arguments)
                timezone = (params.meta or {}).get("itmo.schedule/timezone")
                if timezone is None:
                    result = await schedule.on_date(day)
                elif isinstance(timezone, str):
                    result = await schedule.local_day(
                        date.fromisoformat(day.date), zone_for(timezone)
                    )
                else:
                    raise ToolDataError("invalid_arguments")
            elif params.name == SEARCH_TOOL:
                result = await search_materials(
                    database, MaterialQuery.model_validate(params.arguments)
                )
            elif params.name == "add_reminder":
                query = ReminderQuery.model_validate(params.arguments)
                if writer is None:
                    raise ToolDataError("confirmation_denied")
                result = await writer.consume(query, params.meta)
            else:
                raise ToolDataError("unknown_tool")
        except ValidationError:
            result = ToolFailure(
                code="invalid_arguments", message=ERROR_MESSAGES["invalid_arguments"]
            )
        except ToolDataError as exc:
            result = ToolFailure(code=exc.code, message=str(exc))
        return _result(result)

    async def list_resources(_, __):
        return types.ListResourcesResult(resources=[WEEK_RESOURCE, MATERIALS_RESOURCE])

    async def read_resource(_, params: types.ReadResourceRequestParams):
        if params.uri not in {WEEK_URI, MATERIALS_URI}:
            raise MCPError(RESOURCE_NOT_FOUND, "Ресурс не опубликован на сервере.")
        try:
            body = (
                await schedule.current_week() if params.uri == WEEK_URI else load_corpus().catalog
            )
        except ToolDataError as exc:
            raise MCPError(types.INTERNAL_ERROR, str(exc), {"code": exc.code}) from None
        return types.ReadResourceResult(
            contents=[
                types.TextResourceContents(
                    uri=params.uri,
                    mimeType="application/json",
                    text=body.model_dump_json(),
                )
            ]
        )

    return Server(
        "itmo-student-tools",
        on_list_tools=list_tools,
        on_call_tool=call_tool,
        on_list_resources=list_resources,
        on_read_resource=read_resource,
    )


async def serve(
    settings: ScheduleSettings, database: ReminderDatabase | None, *, allow_write: bool
) -> None:
    pool = await create_pool(database) if database and allow_write else None
    try:
        async with ClientSession() as session, stdio_server() as (read, write):
            server = create_server(
                Weather(session),
                Schedule(settings.path, settings.timezone),
                ReminderWriter(pool) if pool else None,
                database,
            )
            await server.run(read, write, server.create_initialization_options())
    finally:
        if pool:
            await pool.close()


def main() -> int:
    try:
        settings = ScheduleSettings.load()
        database = ReminderDatabase.load()
    except ConfigError as exc:
        print(str(exc), file=sys.stderr)
        return 2
    asyncio.run(serve(settings, database, allow_write=os.environ.get("MCP_REMINDER_WRITER") == "1"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
