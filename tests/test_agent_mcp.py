from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from mcp import StdioServerParameters

from app import agent_mcp
from app.access_policy import LAB2_ACCESS
from app.agent_mcp import MCPTools, ReadCall
from app.health import Observation
from app.mcp_client import Catalog, DiscoveryError
from app.mcp_server import TOOLS
from app.tool_contracts import ToolDataError


async def test_catalog_cache_expires_and_recovers_after_disconnect(monkeypatch, caplog):
    clock = SimpleNamespace(monotonic=lambda: clock.now, now=10.0)
    monkeypatch.setattr(agent_mcp, "time", clock)
    discovery = AsyncMock(
        side_effect=[
            Catalog(TOOLS[:1], ()),
            DiscoveryError("Тестовый сбой соединения."),
            Catalog(TOOLS[1:], ()),
        ]
    )
    monkeypatch.setattr(agent_mcp, "discover_stdio", discovery)
    status = Observation()
    client = MCPTools(StdioServerParameters(command="unused"), observation=status)
    assert [tool.name for tool in (await client.catalog()).tools] == ["get_weather"]
    await client.catalog()
    assert discovery.await_count == 1
    assert status.snapshot() == "ok"

    clock.now += 16
    with pytest.raises(DiscoveryError):
        await client.catalog()
    with pytest.raises(DiscoveryError):
        await client.catalog()
    assert "Тестовый сбой соединения" not in caplog.text
    assert "DiscoveryError" in caplog.text
    assert discovery.await_count == 2
    assert status.snapshot() == "unavailable"
    clock.now += 4
    assert [tool.name for tool in (await client.catalog()).tools] == [
        "get_schedule",
        "add_reminder",
        "search_materials",
    ]
    assert status.snapshot() == "ok"


async def test_transport_rejects_writes_and_oversized_batches(monkeypatch):
    spy = AsyncMock()
    monkeypatch.setattr(MCPTools, "_read", spy)
    client = MCPTools(StdioServerParameters(command="unused"))
    with pytest.raises(ToolDataError, match="недоступна"):
        await client.read((ReadCall("add_reminder", {}),), access=LAB2_ACCESS)
    with pytest.raises(ToolDataError, match="Аргументы"):
        await client.read((ReadCall("get_weather", {}),) * 3, access=LAB2_ACCESS)
    spy.assert_not_awaited()
