"""Собственный stdio MCP-сервер инструментов чтения."""

import asyncio
import sys
from typing import Annotated

from aiohttp import ClientSession
from mcp import types
from mcp.server import Server
from mcp.server.stdio import stdio_server
from mcp.shared.exceptions import MCPError
from pydantic import Field, TypeAdapter, ValidationError

from app.config import ConfigError, ReminderDatabase, ScheduleSettings
from app.db import create_pool
from app.reminder_time import ReminderQuery, ReminderReceipt
from app.reminders import ReminderWriter
from app.schedule import WEEK_URI, DailySchedule, Schedule, ScheduleQuery
from app.tool_contracts import ERROR_MESSAGES, ToolDataError, ToolFailure, ToolModel
from app.weather import AmbiguousCity, CityNotFound, Weather, WeatherCurrent, WeatherQuery

RESOURCE_NOT_FOUND = -32002

WEATHER_OUTPUT = TypeAdapter(
    Annotated[
        WeatherCurrent | CityNotFound | AmbiguousCity | ToolFailure, Field(discriminator="status")
    ]
)
SCHEDULE_OUTPUT = TypeAdapter(Annotated[DailySchedule | ToolFailure, Field(discriminator="status")])
REMINDER_OUTPUT = TypeAdapter(
    Annotated[ReminderReceipt | ToolFailure, Field(discriminator="status")]
)

TOOLS = (
    types.Tool(
        name="get_weather",
        description=(
            "Текущая погода Open-Meteo. Город в именительном падеже. "
            "Страну и регион включай только из запроса, даже если они очевидны. "
            "Примеры city: 'Валенсия' → 'Валенсия'; "
            "'Валенсия, Испания' → 'Валенсия, Испания'."
        ),
        inputSchema=WeatherQuery.model_json_schema(),
        outputSchema={"type": "object", **WEATHER_OUTPUT.json_schema()},
        annotations=types.ToolAnnotations(readOnlyHint=True, openWorldHint=True),
    ),
    types.Tool(
        name="get_schedule",
        description="Расписание на дату YYYY-MM-DD; сегодня и завтра считай от даты группы.",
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
)
WEEK_RESOURCE = types.Resource(
    name="Расписание на текущую неделю",
    description="Семь календарных дней, с понедельника по воскресенье в зоне расписания.",
    uri=WEEK_URI,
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


def create_server(weather: Weather, schedule: Schedule, writer: ReminderWriter | None) -> Server:
    async def list_tools(_, __):
        return types.ListToolsResult(tools=list(TOOLS))

    async def call_tool(_, params: types.CallToolRequestParams):
        try:
            if params.name == "get_weather":
                selected_id = (params.meta or {}).get("itmo.weather/selection")
                if selected_id is not None and (type(selected_id) is not int or selected_id <= 0):
                    raise ToolDataError("invalid_arguments")
                result = await weather.for_city(
                    WeatherQuery.model_validate(params.arguments), selected_id=selected_id
                )
            elif params.name == "get_schedule":
                result = await schedule.on_date(ScheduleQuery.model_validate(params.arguments))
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
        return types.ListResourcesResult(resources=[WEEK_RESOURCE])

    async def read_resource(_, params: types.ReadResourceRequestParams):
        if params.uri != WEEK_URI:
            raise MCPError(RESOURCE_NOT_FOUND, "Ресурс не опубликован на сервере.")
        try:
            week = await schedule.current_week()
        except ToolDataError as exc:
            raise MCPError(types.INTERNAL_ERROR, str(exc), {"code": exc.code}) from None
        return types.ReadResourceResult(
            contents=[
                types.TextResourceContents(
                    uri=WEEK_URI,
                    mimeType="application/json",
                    text=week.model_dump_json(),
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


async def serve(settings: ScheduleSettings, database: ReminderDatabase | None) -> None:
    pool = await create_pool(database) if database else None
    try:
        async with ClientSession() as session, stdio_server() as (read, write):
            server = create_server(
                Weather(session),
                Schedule(settings.path, settings.timezone),
                ReminderWriter(pool) if pool else None,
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
    asyncio.run(serve(settings, database))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
