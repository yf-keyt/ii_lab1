import json
import sys
from contextlib import asynccontextmanager

import pytest
from jsonschema import Draft202012Validator
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from mcp.shared.exceptions import MCPError
from test_schedule import LESSON, write_schedule
from test_weather import OTHER_KAZAN
from test_weather import weather_api as weather_api

from app import weather as weather_module
from app.materials import MATERIALS_URI, SEARCH_TOOL, MaterialCatalog, load_corpus
from app.schedule import WEEK_URI


@asynccontextmanager
async def connect(path, zone="UTC", *, args=None):
    parameters = StdioServerParameters(
        command=sys.executable,
        args=args or ["-m", "app.mcp_server"],
        env={"SCHEDULE_PATH": str(path), "SCHEDULE_TIMEZONE": zone},
    )
    async with stdio_client(parameters) as (read, write):
        async with ClientSession(read, write, read_timeout_seconds=8) as session:
            await session.initialize()
            yield session


async def test_real_stdio_server_lists_tools_and_week_and_serves_schedule(tmp_path):
    path = write_schedule(tmp_path / "schedule.json", [{"date": "2026-10-12", "lessons": [LESSON]}])
    async with connect(path) as client:
        tools = {tool.name: tool for tool in (await client.list_tools()).tools}
        assert set(tools) == {"get_weather", "get_schedule", "add_reminder", SEARCH_TOOL}
        for tool in tools.values():
            assert tool.annotations.read_only_hint is (tool.name != "add_reminder")
            Draft202012Validator.check_schema(tool.input_schema)
            Draft202012Validator.check_schema(tool.output_schema)
        assert [resource.uri for resource in (await client.list_resources()).resources] == [
            WEEK_URI,
            MATERIALS_URI,
        ]
        materials = (await client.read_resource(MATERIALS_URI)).contents[0]
        assert materials.mime_type == "application/json"
        assert MaterialCatalog.model_validate_json(materials.text) == load_corpus().catalog

        result = await client.call_tool("get_schedule", {"date": "2026-10-12"})
        assert not result.is_error
        assert result.structured_content == {
            "status": "ok",
            "source": "Фикстура",
            "date": "2026-10-12",
            "lessons": [LESSON],
            "timezone": "UTC",
        }
        absent = await client.call_tool("get_schedule", {"date": "2026-10-13"})
        assert absent.structured_content["lessons"] == []

        content = (await client.read_resource(WEEK_URI)).contents[0]
        assert content.uri == WEEK_URI
        assert content.mime_type == "application/json"
        week = json.loads(content.text)
        assert week["source"] == "Фикстура"
        assert week["timezone"] == "UTC"
        assert len(week["days"]) == 7


async def test_real_stdio_server_returns_structured_failures_without_input_leaks(tmp_path):
    missing_path = tmp_path / "private-path.json"
    async with connect(missing_path) as client:
        for name, args, expected in (
            (
                "get_schedule",
                {"date": "2026-10-12", "path": str(missing_path)},
                "invalid_arguments",
            ),
            ("get_schedule", {"date": "2026-02-29"}, "invalid_arguments"),
            ("get_schedule", {"date": "2026-10-12"}, "schedule_unavailable"),
            ("get_weather", {"city": "Казань", "url": "private-value"}, "invalid_arguments"),
            ("get_weather", {"city": " "}, "invalid_arguments"),
            ("get_weather", {}, "invalid_arguments"),
            (SEARCH_TOOL, {"query": "MCP", "path": str(missing_path)}, "invalid_arguments"),
            (SEARCH_TOOL, {"query": "MCP", "limit": True}, "invalid_arguments"),
            (SEARCH_TOOL, {"query": "MCP", "limit": 6}, "invalid_arguments"),
            (SEARCH_TOOL, {"query": "MCP"}, "materials_unavailable"),
            ("missing_tool", {}, "unknown_tool"),
        ):
            result = await client.call_tool(name, args)
            assert result.is_error
            assert result.structured_content["code"] == expected
            assert "private" not in result.model_dump_json()
        with pytest.raises(MCPError, match="Ресурс не опубликован"):
            await client.read_resource("file:///private-value")
        with pytest.raises(MCPError, match="недоступен") as error:
            await client.read_resource(WEEK_URI)
        assert error.value.data == {"code": "schedule_unavailable"}
        assert "private" not in str(error.value)


async def test_weather_results_over_stdio(tmp_path, weather_api):
    state, _ = weather_api
    script = (
        "import sys; from app import weather, mcp_server; "
        "weather.GEOCODING_URL, weather.FORECAST_URL = sys.argv[1:]; "
        "raise SystemExit(mcp_server.main())"
    )
    args = ["-c", script, weather_module.GEOCODING_URL, weather_module.FORECAST_URL]
    async with connect(tmp_path / "not-needed.json", args=args) as client:
        result = await client.call_tool("get_weather", {"city": "Казань"})
        assert not result.is_error
        assert result.structured_content["status"] == "ok"
        assert result.structured_content["wind_unit"] == "km/h"
        assert result.structured_content["place"]["region"] == "Татарстан"

        state["geo"]["results"].append(OTHER_KAZAN)
        result = await client.call_tool("get_weather", {"city": "Казань"})
        assert not result.is_error
        assert result.structured_content["status"] == "ambiguous"
        assert len(result.structured_content["candidates"]) == 2
        selected = await client.call_tool(
            "get_weather", {"city": "Казань"}, meta={"itmo.weather/selection": OTHER_KAZAN["id"]}
        )
        assert selected.structured_content["place"]["id"] == OTHER_KAZAN["id"]
        missing = await client.call_tool(
            "get_weather", {"city": "Казань"}, meta={"itmo.weather/selection": 9000000}
        )
        assert missing.structured_content["status"] == "not_found"

        state["geo"]["results"] = []
        result = await client.call_tool("get_weather", {"city": "Казань"})
        assert not result.is_error
        assert result.structured_content["status"] == "not_found"

        state["geo_statuses"] = [429]
        result = await client.call_tool("get_weather", {"city": "Казань"})
        assert result.is_error
        assert result.structured_content["code"] == "weather_unavailable"
