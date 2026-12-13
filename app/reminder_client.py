"""Доверенный вызов записи с приватными метаданными через MCP stdio."""

import json
import os
import sys

import anyio
from mcp import ClientSession, StdioServerParameters, types
from mcp.client.stdio import stdio_client
from mcp.shared.exceptions import MCPError
from pydantic import ValidationError

from app.access_policy import Access, require_tool, require_write
from app.config import Settings
from app.mcp_client import _discover
from app.reminder_time import ReminderReceipt
from app.reminders import AuthorizedReminder
from app.tool_contracts import ToolDataError, ToolFailure


def reminder_server_parameters(settings: Settings) -> StdioServerParameters:
    return StdioServerParameters(
        command=sys.executable,
        args=["-m", "app.mcp_server"],
        env={
            "MCP_REMINDER_WRITER": "1",
            "POSTGRES_HOST": settings.postgres_host,
            "POSTGRES_PORT": str(settings.postgres_port),
            "POSTGRES_DB": settings.postgres_db,
            "POSTGRES_USER": settings.mcp_postgres_user or settings.postgres_user,
            "POSTGRES_PASSWORD": settings.mcp_postgres_password or settings.postgres_password,
        },
    )


class ReminderMCPClient:
    def __init__(self, server: StdioServerParameters):
        self.server = server

    async def consume(self, action: AuthorizedReminder, *, access: Access) -> ReminderReceipt:
        require_write(access)
        try:
            with open(os.devnull, "w", encoding="utf-8") as stderr:  # noqa: ASYNC230
                async with stdio_client(self.server, errlog=stderr) as (read, write):
                    async with ClientSession(read, write) as session:
                        with anyio.fail_after(10):
                            catalog = await _discover(session)
                            require_tool(catalog, access, "add_reminder")
                            result = await session.call_tool(
                                "add_reminder", action.query.model_dump(), meta=action.metadata
                            )
        except (MCPError, TimeoutError, OSError, ValueError, RuntimeError, ExceptionGroup):
            raise ToolDataError("reminder_unavailable") from None
        try:
            if not isinstance(result, types.CallToolResult) or result.result_type != "complete":
                raise ValueError
            if result.is_error:
                failure = ToolFailure.model_validate(result.structured_content)
                if failure.code in {"confirmation_denied", "confirmation_expired"}:
                    raise ToolDataError(failure.code)
                raise ValueError
            receipt = ReminderReceipt.model_validate_json(json.dumps(result.structured_content))
            if receipt.remind_at.isoformat() != action.query.remind_at:
                raise ValueError
            return receipt
        except (ValidationError, TypeError, ValueError):
            raise ToolDataError("reminder_unavailable") from None
