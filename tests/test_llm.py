import asyncio
from dataclasses import replace

import pytest
from aiohttp import ClientSession, web

from app.config import Settings
from app.llm import Completion, FunctionTool, LLMClient, LLMError, ToolCall, ToolCallCompletion


@pytest.fixture
async def endpoint(unused_tcp_port):
    state = {
        "status": 200,
        "body": {
            "choices": [{"message": {"content": "Ответ"}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 20, "completion_tokens": 5, "total_tokens": 25},
        },
        "delay": 0,
        "requests": [],
    }

    async def handler(request):
        state["requests"].append((request.headers.get("Authorization"), await request.json()))
        if state["delay"]:
            await asyncio.sleep(state["delay"])
        body = state["responses"].pop(0) if state.get("responses") else state["body"]
        return web.json_response(body, status=state["status"])

    app = web.Application()
    app.router.add_post("/v1/chat/completions", handler)
    runner = web.AppRunner(app)
    await runner.setup()
    await web.TCPSite(runner, "127.0.0.1", unused_tcp_port).start()
    settings = Settings(
        bot_token="fake",
        postgres_password="fake",
        llm_api_key="fake-key",
        llm_base_url=f"http://127.0.0.1:{unused_tcp_port}/v1",
    )
    async with ClientSession() as session:
        yield state, LLMClient(settings, session)
    await runner.cleanup()


@pytest.mark.parametrize("effort", ["", "low"])
async def test_optional_reasoning_parameter(endpoint, effort):
    state, client = endpoint
    client.settings = replace(client.settings, llm_reasoning_effort=effort)
    await client.complete([], 0.3)
    payload = state["requests"][0][1]
    assert "reasoning" not in payload
    if effort:
        assert payload["reasoning_effort"] == effort
    else:
        assert "reasoning_effort" not in payload


async def test_exact_http_payload_and_usage(endpoint):
    state, client = endpoint
    messages = [{"role": "system", "content": "prompt"}, {"role": "user", "content": "text"}]
    answer = await client.complete(messages, 0.0)
    assert answer.text == "Ответ"
    assert answer.usage == {"prompt_tokens": 20, "completion_tokens": 5, "total_tokens": 25}
    assert state["requests"] == [
        (
            "Bearer fake-key",
            {
                "model": "nvidia/nemotron-3-ultra-550b-a55b:free",
                "messages": messages,
                "temperature": 0.0,
                "max_tokens": 2048,
                "reasoning": {"enabled": False},
                "stream": False,
            },
        )
    ]


@pytest.mark.parametrize(
    "status,kind",
    [(429, "quota"), (401, "unavailable"), (500, "unavailable"), (302, "unavailable")],
)
async def test_provider_errors_do_not_expose_body(endpoint, status, kind):
    state, client = endpoint
    state.update(status=status, body={"error": "fake-key secret dialogue"})
    with pytest.raises(LLMError) as exc:
        await client.complete([], 0.3)
    assert str(exc.value) == kind


@pytest.mark.parametrize(
    "body",
    [
        {},
        {"choices": []},
        {"choices": [{"message": {"content": ""}, "finish_reason": "stop"}]},
        {"choices": [{"message": {"content": None}, "finish_reason": "stop"}]},
        {"choices": [{"message": {"content": "a"}, "finish_reason": "tool_calls"}]},
        {"choices": [{"message": {"content": "\x00"}, "finish_reason": "stop"}]},
    ],
)
async def test_invalid_success_response(endpoint, body):
    state, client = endpoint
    state["body"] = body
    with pytest.raises(LLMError, match="invalid"):
        await client.complete([], 0.3)


async def test_timeout_and_invalid_temperature(endpoint):
    state, client = endpoint
    state["delay"] = 0.1
    client.settings = replace(client.settings, llm_timeout=0.01)
    with pytest.raises(LLMError, match="timeout"):
        await client.complete([], 0.3)
    with pytest.raises(ValueError):
        await client.complete([], float("nan"))


async def test_response_size_bounded(endpoint):
    state, client = endpoint
    state["body"] = {"choices": [{"message": {"content": "x" * 300000}, "finish_reason": "stop"}]}
    with pytest.raises(LLMError, match="invalid"):
        await client.complete([], 0.3)


WEATHER = FunctionTool("get_weather", "Текущая погода", {"type": "object"})


def tool_call(arguments='{"city":"Казань"}', *, call_id="call_1", name="get_weather"):
    return {
        "id": call_id,
        "type": "function",
        "function": {"name": name, "arguments": arguments},
    }


def tool_response(calls, *, finish_reason="tool_calls"):
    return {
        "choices": [
            {"message": {"content": None, "tool_calls": calls}, "finish_reason": finish_reason}
        ],
        "usage": {"prompt_tokens": 2, "completion_tokens": 3},
    }


async def test_native_tool_calls_can_return_no_text_and_keep_ids_and_order(endpoint):
    state, client = endpoint
    state["body"] = tool_response([tool_call(), tool_call('{"city":"Омск"}', call_id="call_2")])
    answer = await client.complete_with_tools([], 0.3, (WEATHER,))
    assert answer == ToolCallCompletion(
        (
            ToolCall("call_1", "get_weather", {"city": "Казань"}),
            ToolCall("call_2", "get_weather", {"city": "Омск"}),
        ),
        None,
        {"prompt_tokens": 2, "completion_tokens": 3},
    )
    payload = state["requests"][0][1]
    assert payload["tool_choice"] == "auto"
    assert payload["tools"] == [
        {
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Текущая погода",
                "parameters": {"type": "object"},
            },
        }
    ]
    assert "provider" not in payload
    with pytest.raises(LLMError, match="invalid"):
        await client.complete([], 0.3)


async def test_tool_enabled_request_can_return_an_ordinary_answer(endpoint):
    state, client = endpoint
    assert isinstance(await client.complete_with_tools([], 0.3, (WEATHER,)), Completion)
    assert isinstance(await client.complete_with_tools([], 0.3, ()), Completion)
    assert "tools" not in state["requests"][-1][1]
    with pytest.raises(ValueError, match="Duplicate tool names"):
        await client.complete_with_tools([], 0.3, (WEATHER, WEATHER))
    assert len(state["requests"]) == 2


@pytest.mark.parametrize(
    "calls",
    [
        [],
        [tool_call("{")],
        [tool_call("[]")],
        [tool_call('{"city":"а","city":"б"}')],
        [tool_call('{"value":NaN}')],
        [tool_call('{"value":1e9999}')],
        [tool_call('{"value":"\\ud800"}')],
        [tool_call(name="unknown")],
        [tool_call(call_id="with space")],
        [tool_call(), tool_call()],
    ],
)
async def test_invalid_tool_calls_are_rejected_without_leaking_arguments(endpoint, calls):
    state, client = endpoint
    state["body"] = tool_response(calls)
    with pytest.raises(LLMError, match="^invalid$"):
        await client.complete_with_tools([], 0.3, (WEATHER,))


@pytest.mark.parametrize("reason", ["stop", "length"])
async def test_rejects_calls_without_complete_tool_finish_reason(endpoint, reason):
    state, client = endpoint
    state["body"] = tool_response([tool_call()], finish_reason=reason)
    state["body"]["choices"][0]["message"]["content"] = "Частичный текст"
    with pytest.raises(LLMError, match="invalid"):
        await client.complete_with_tools([], 0.3, (WEATHER,))


async def test_openrouter_tool_requests_require_compatible_free_provider(endpoint, monkeypatch):
    state, client = endpoint
    post = client.session.post
    local_url = client.settings.llm_base_url
    client.settings = replace(client.settings, llm_base_url="https://openrouter.ai/api/v1")
    monkeypatch.setattr(
        client.session, "post", lambda _, **kwargs: post(local_url + "/chat/completions", **kwargs)
    )
    await client.complete_with_tools([], 0.3, (WEATHER,))
    assert state["requests"][-1][1]["provider"] == {
        "require_parameters": True,
        "max_price": {"prompt": 0, "completion": 0, "request": 0},
    }


async def test_forced_native_function_uses_named_tool_choice(endpoint):
    state, client = endpoint
    state["body"] = tool_response([tool_call()])
    await client.complete_with_tools([], 0.3, (WEATHER,), force_tool="get_weather")
    assert state["requests"][-1][1]["tool_choice"] == {
        "type": "function",
        "function": {"name": "get_weather"},
    }
    with pytest.raises(ValueError, match="Forced tool"):
        await client.complete_with_tools([], 0.3, (WEATHER,), force_tool="missing")
    assert len(state["requests"]) == 1


async def test_json_response_format_is_opt_in(endpoint):
    state, client = endpoint
    await client.complete([], 0.3, json_mode=True)
    await client.complete([], 0.3)
    assert state["requests"][0][1]["response_format"] == {"type": "json_object"}
    assert "response_format" not in state["requests"][1][1]
