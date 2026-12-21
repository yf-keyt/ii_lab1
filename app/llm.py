import asyncio
import json
import logging
import time
import uuid
from dataclasses import dataclass
from typing import Any

import aiohttp

from app.config import Settings
from app.tracing import span

logger = logging.getLogger(__name__)
TEMPERATURES = (0.0, 0.3, 0.7, 1.0)


class LLMError(Exception):
    def __init__(self, kind: str):
        self.kind = kind
        super().__init__(kind)


@dataclass(frozen=True)
class Completion:
    text: str
    usage: dict[str, int]
    finish_reason: str


@dataclass(frozen=True)
class FunctionTool:
    name: str
    description: str
    parameters: dict[str, Any]


def tool_options_for(tools, force_tool=None):
    if not tools:
        return {}
    return {
        "tools": [
            {
                "type": "function",
                "function": {
                    "name": tool.name,
                    "description": tool.description,
                    "parameters": tool.parameters,
                },
            }
            for tool in tools
        ],
        "tool_choice": (
            {"type": "function", "function": {"name": force_tool}} if force_tool else "auto"
        ),
    }


@dataclass(frozen=True)
class ToolCall:
    id: str
    name: str
    arguments: dict[str, Any]


@dataclass(frozen=True)
class ToolCallCompletion:
    calls: tuple[ToolCall, ...]
    text: str | None
    usage: dict[str, int]


def _json_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("Duplicate JSON key")
    return result


def _invalid_constant(_: str) -> None:
    raise ValueError("Invalid JSON number")


def _decode_response(raw: bytearray, allowed: set[str]) -> Completion | ToolCallCompletion:
    data = json.loads(raw, object_pairs_hook=_json_object, parse_constant=_invalid_constant)
    choice = data["choices"][0]
    message = choice["message"]
    if not isinstance(message, dict):
        raise ValueError
    content = message.get("content")
    if content is not None:
        if not isinstance(content, str) or "\x00" in content:
            raise ValueError
        content.encode("utf-8")
    usage = data.get("usage")
    if usage is None:
        usage = {}
    if not isinstance(usage, dict):
        raise ValueError
    usage = {
        key: count
        for key, count in usage.items()
        if key in {"prompt_tokens", "completion_tokens", "total_tokens"}
        and type(count) is int
        and count >= 0
    }

    reason = choice["finish_reason"]
    calls = message.get("tool_calls")
    if reason in {"stop", "length"} and (calls is None or calls == []):
        if not content or not content.strip():
            raise ValueError
        return Completion(content, usage, reason)
    if reason != "tool_calls" or not allowed or not isinstance(calls, list) or not calls:
        raise ValueError

    parsed = []
    seen = set()
    for call in calls:
        call_id = call["id"]
        function = call["function"]
        name = function["name"]
        if (
            call["type"] != "function"
            or not isinstance(call_id, str)
            or not call_id
            or not call_id.isascii()
            or not call_id.isprintable()
            or any(char.isspace() for char in call_id)
            or call_id in seen
            or not isinstance(name, str)
            or name not in allowed
            or not isinstance(function["arguments"], str)
        ):
            raise ValueError
        arguments = json.loads(
            function["arguments"], object_pairs_hook=_json_object, parse_constant=_invalid_constant
        )
        if not isinstance(arguments, dict):
            raise ValueError
        # Reject decoded lone surrogates and numbers outside finite JSON representation.
        json.dumps(arguments, ensure_ascii=False, allow_nan=False).encode("utf-8")
        parsed.append(ToolCall(call_id, name, arguments))
        seen.add(call_id)
    return ToolCallCompletion(tuple(parsed), content, usage)


class LLMClient:
    def __init__(self, settings: Settings, session: aiohttp.ClientSession, *, observation=None):
        self.observation = observation
        self.settings = settings
        self.session = session

    async def complete(
        self, messages: list[dict[str, str]], temperature: float, *, json_mode: bool = False
    ) -> Completion:
        result = await self._request(messages, temperature, (), json_mode=json_mode)
        if isinstance(result, Completion):
            return result
        raise LLMError("invalid")

    async def structured_arguments(self, messages: list[dict], tool: FunctionTool) -> dict:
        """Only the response schema is exposed to the external model, without MCP rights."""
        result = await self.complete_with_tools(messages, 0.0, (tool,), force_tool=tool.name)
        if (
            not isinstance(result, ToolCallCompletion)
            or len(result.calls) != 1
            or result.calls[0].name != tool.name
        ):
            raise LLMError("invalid")
        return result.calls[0].arguments

    async def complete_with_tools(
        self,
        messages: list[dict[str, Any]],
        temperature: float,
        tools: tuple[FunctionTool, ...],
        *,
        force_tool: str | None = None,
    ) -> Completion | ToolCallCompletion:
        return await self._request(messages, temperature, tools, force_tool=force_tool)

    async def _request(
        self,
        messages: list[dict[str, Any]],
        temperature: float,
        tools: tuple[FunctionTool, ...],
        *,
        force_tool: str | None = None,
        json_mode: bool = False,
    ) -> Completion | ToolCallCompletion:
        with span("llm", "complete", model=self.settings.llm_model) as observation:
            try:
                result = await self._complete(
                    messages, temperature, tools, force_tool=force_tool, json_mode=json_mode
                )
            except LLMError as exc:
                observation.fail(exc.kind)
                raise
            observation.usage(result.usage)
            return result

    async def _complete(
        self,
        messages: list[dict[str, Any]],
        temperature: float,
        tools: tuple[FunctionTool, ...],
        *,
        force_tool: str | None = None,
        json_mode: bool = False,
    ) -> Completion | ToolCallCompletion:
        if temperature not in TEMPERATURES:
            raise ValueError("Invalid temperature")
        allowed = {tool.name for tool in tools}
        if len(allowed) != len(tools):
            raise ValueError("Duplicate tool names")
        if force_tool is not None and force_tool not in allowed:
            raise ValueError("Forced tool is not offered")
        tool_options = tool_options_for(tools, force_tool)
        if tools and self.settings.llm_base_url == "https://openrouter.ai/api/v1":
            tool_options["provider"] = {
                "require_parameters": True,
                "max_price": {"prompt": 0, "completion": 0, "request": 0},
            }
        request_id = uuid.uuid4().hex
        started = time.monotonic()
        status = "error"
        logger.info("llm_start request=%s model=%s", request_id, self.settings.llm_model)
        try:
            async with self.session.post(
                self.settings.llm_base_url + "/chat/completions",
                headers={"Authorization": "Bearer " + self.settings.llm_api_key},
                json={
                    "model": self.settings.llm_model,
                    "messages": messages,
                    "temperature": temperature,
                    "max_tokens": self.settings.llm_max_output_tokens,
                    "stream": False,
                    **({"response_format": {"type": "json_object"}} if json_mode else {}),
                    **tool_options,
                    **(
                        {"reasoning": {"enabled": False}}
                        if self.settings.llm_reasoning_effort == "none"
                        else (
                            {"reasoning_effort": self.settings.llm_reasoning_effort}
                            if self.settings.llm_reasoning_effort
                            else {}
                        )
                    ),
                },
                timeout=aiohttp.ClientTimeout(total=self.settings.llm_timeout),
                allow_redirects=False,
            ) as response:
                if response.status != 200:
                    raise LLMError("quota" if response.status == 429 else "unavailable")
                # Never read or log an unbounded provider error body.
                raw = bytearray()
                async for chunk in response.content.iter_chunked(8192):
                    raw.extend(chunk)
                    if len(raw) > 262144:
                        raise LLMError("invalid")
                try:
                    result = _decode_response(raw, allowed)
                except (ValueError, KeyError, IndexError, TypeError, RecursionError):
                    raise LLMError("invalid") from None
                status = "success"
                usage = result.usage
                logger.info(
                    "llm_usage request=%s prompt_tokens=%s completion_tokens=%s total_tokens=%s",
                    request_id,
                    usage.get("prompt_tokens"),
                    usage.get("completion_tokens"),
                    usage.get("total_tokens"),
                )
                return result
        except TimeoutError:
            status = "timeout"
            raise LLMError("timeout") from None
        except (aiohttp.ClientError, OSError):
            raise LLMError("unavailable") from None
        except LLMError as exc:
            status = exc.kind
            raise
        except asyncio.CancelledError:
            status = "cancelled"
            raise
        finally:
            if self.observation is not None:
                self.observation.record("ok" if status == "success" else status)
            logger.info(
                "llm_end request=%s model=%s status=%s duration_ms=%d",
                request_id,
                self.settings.llm_model,
                status,
                (time.monotonic() - started) * 1000,
            )
