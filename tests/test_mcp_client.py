import json
import subprocess
import sys
from pathlib import Path

import pytest
from mcp import StdioServerParameters

from app import mcp_client
from app.mcp_client import DiscoveryError, discover_stdio

SERVER = Path(__file__).with_name("fixtures") / "mcp_catalog_server.py"


def parameters(mode="healthy"):
    return StdioServerParameters(command=sys.executable, args=[str(SERVER), mode])


async def test_stdio_discovers_paginated_tools_and_resources(monkeypatch):
    monkeypatch.setenv("ITMO_TEST_BOT_TOKEN", "synthetic-secret")
    catalog = await discover_stdio(parameters())
    assert [tool.name for tool in catalog.tools] == ["get_weather", "get_schedule", "add_reminder"]
    assert [resource.uri for resource in catalog.resources] == ["schedule://current-week"]
    assert all(tool.output_schema["type"] == "object" for tool in catalog.tools)
    offered = catalog.function_tools({"get_weather", "missing"})
    assert [tool.name for tool in offered] == ["get_weather"]
    assert offered[0].parameters == catalog.tools[0].input_schema


@pytest.mark.parametrize("mode", ["invalid_schema", "no_output", "duplicate", "loop"])
async def test_stdio_rejects_malformed_catalog(mode):
    with pytest.raises(DiscoveryError, match="некорректный каталог"):
        await discover_stdio(parameters(mode))


@pytest.mark.parametrize("limit", ["MAX_CATALOG_PAGES", "MAX_CATALOG_ITEMS"])
async def test_stdio_enforces_catalog_limits(monkeypatch, limit):
    monkeypatch.setattr(mcp_client, limit, 1)
    with pytest.raises(DiscoveryError, match="некорректный каталог"):
        await discover_stdio(parameters())


async def test_stdio_timeout_stops_child_and_a_later_connection_succeeds(tmp_path):
    exited = tmp_path / "shutdown"
    command = StdioServerParameters(
        command=sys.executable,
        args=[
            "-c",
            "import atexit, pathlib, sys; "
            "atexit.register(pathlib.Path(sys.argv[1]).touch); sys.stdin.read()",
            str(exited),
        ],
    )
    with pytest.raises(DiscoveryError, match="Истекло время"):
        await discover_stdio(command, timeout_seconds=1)
    assert exited.is_file()
    assert len((await discover_stdio(parameters())).tools) == 3


async def test_stdio_process_error_and_missing_executable(tmp_path):
    with pytest.raises(DiscoveryError, match="недоступен|stdio-сессию"):
        await discover_stdio(parameters("crash"))
    with pytest.raises(DiscoveryError, match="stdio-сессию"):
        await discover_stdio(StdioServerParameters(command=str(tmp_path / "missing")))


@pytest.mark.parametrize("timeout_seconds", [0, -1, float("inf")])
async def test_invalid_discovery_timeout(timeout_seconds):
    with pytest.raises(ValueError, match="timeout"):
        await discover_stdio(parameters(), timeout_seconds=timeout_seconds)


def test_discovery_cli_outputs_schemas_and_hides_protocol_diagnostics():
    command = [sys.executable, "-m", "app.mcp_client", "--", sys.executable, str(SERVER)]
    result = subprocess.run(command, capture_output=True, text=True, timeout=15, check=True)
    data = json.loads(result.stdout)
    assert data["resources"] == ["schedule://current-week"]
    assert {tool["name"] for tool in data["tools"]} == {
        "get_weather",
        "get_schedule",
        "add_reminder",
    }
    assert all("outputSchema" in tool and "inputSchema" in tool for tool in data["tools"])

    failure = subprocess.run(
        [*command, "noisy"], capture_output=True, text=True, timeout=15, check=False
    )
    assert failure.returncode == 1
    assert failure.stdout == ""
    assert "not JSON" not in failure.stderr
    assert "Traceback" not in failure.stderr
