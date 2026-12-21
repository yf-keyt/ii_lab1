import asyncio
import logging
from unittest.mock import AsyncMock

import pytest
from aiogram import Bot
from aiogram.utils.chat_action import ChatActionSender
from test_agent import OWNER, WEATHER, calls, result, text_reply, weather
from test_agent import harness as harness
from test_weather import KAZAN, OTHER_KAZAN
from test_weather import weather_api as weather_api

from app.config import Settings
from app.handlers.agent import format_reply
from app.llm import Completion, LLMError, ToolCall
from app.logging_setup import configure_logging
from app.prompts import PROMPTS
from app.storage import Preferences
from app.weather import Weather, WeatherQuery


@pytest.mark.parametrize(
    "spelling",
    [
        "спб",
        "СПБ",
        "С.П.Б.",
        "Питер",
        "пИтеРе",
        "Петербург",
        "Петербурге",
        "Санкт Петербург",
        "spb",
    ],
)
async def test_alias_used_for_query_and_match(weather_api, spelling, harness):
    state, session = weather_api
    state["geo"]["results"] = [dict(KAZAN, name="Санкт-Петербург")]
    agent, chat = harness
    llm = agent.dialogue.client.complete_with_tools
    llm.return_value = calls(ToolCall("w", "get_weather", {"city": "Санкт-Петербург, RU"}))

    async def read(requests):
        value = await Weather(session).for_city(WeatherQuery.model_validate(requests[0].arguments))
        assert value.status == "ok" and value.place.matches("Санкт-Петербург, RU")
        return (result(value.model_dump(mode="json")),)

    agent.mcp.read.side_effect = read
    await agent.respond(chat, OWNER, f"Погода {spelling}, RU")
    assert spelling in llm.await_args_list[0].args[0][-1]["content"]
    assert WeatherQuery(city=spelling).city == spelling
    assert state["requests"][0][1]["name"] == "Санкт-Петербург"
    assert state["requests"][0][1]["countryCode"] == "RU"
    assert WeatherQuery(city="Питерка").city == "Питерка"


@pytest.mark.parametrize(
    "second, status",
    [
        (199, "ok"),
        (200, "ambiguous"),
        (201, "ambiguous"),
        (1000, "ambiguous"),
        (None, "ok"),
        (0, "ok"),
    ],
)
async def test_strict_five_times_rule_and_manual_override(weather_api, second, status):
    state, session = weather_api
    state["geo"]["results"] = [
        dict(OTHER_KAZAN, population=second, latitude=56.1),
        dict(KAZAN, population=1000),
        dict(KAZAN, id=79, population=10, latitude=58.01),
        dict(KAZAN, id=87, population=100000, name="Казань-Омга"),
    ]
    client = Weather(session)
    query = WeatherQuery(city="Казань")
    value = await client.for_city(query)
    assert value.status == status
    if status == "ok":
        assert value.place.id == KAZAN["id"]
        assert {p.id for p in value.alternatives} == {123, 79, 87}
        assert state["requests"][-1][1]["latitude"] == "55.79"
    else:
        assert len(state["requests"]) == 1
        assert {p.id for p in value.candidates} == {123, 551487, 79, 87}
    chosen = await client.for_city(query, selected_id=123)
    assert chosen.status == "ok" and chosen.place.id == 123
    assert state["requests"][-1][1]["latitude"] == "56.1"


def places(city="Казань", count=2):
    base = weather().structured_content["place"]
    return [
        dict(
            base,
            name=city,
            id=i + 1,
            latitude=56.11 + i / 1000,
            longitude=50.55,
            population=1000 - i,
        )
        for i in range(count)
    ]


def ambiguous(city="Казань", count=2):
    return result(
        {"status": "ambiguous", "source": "Open-Meteo", "candidates": places(city, count)}
    )


def current(place, alternatives=None):
    value = weather()
    value.structured_content["place"] = place
    if alternatives is not None:
        value.structured_content["alternatives"] = alternatives
    return value


def blocks(parts):
    out = []
    for part in parts:
        raw = part.text.encode("utf-16-le")
        out.extend(
            raw[e.offset * 2 : (e.offset + e.length) * 2].decode("utf-16-le")
            for e in part.entities or []
            if e.type == "pre"
        )
    return out


@pytest.mark.parametrize("auto", [False, True])
async def test_telegram_copy_block_per_city_with_unique_coordinates(harness, auto):
    agent, session = harness
    first, second = places()
    first["population"] = 100000
    item = current(first, [second]) if auto else ambiguous()
    agent.mcp.read.return_value = (item,)
    agent.dialogue.client.complete_with_tools.side_effect = [
        calls(WEATHER),
        Completion('{"order":"original"}', {}, "stop"),
    ]
    answer = await agent.respond(session, OWNER, "Какая погода в Казани?")
    reply = format_reply(answer)
    options = blocks(reply.parts)
    assert len(set(options)) == 2 and all("Казань" in x and "56.11" in x for x in options)
    assert ("°C" in answer.text) == auto
    assert "возможно" in answer.text.lower()
    assert "Казань" in answer.decision.arguments
    assert len({row[0].text.split(". ", 1)[-1] for row in reply.markup.inline_keyboard}) == 2


async def test_both_ambiguous_weather_requests_have_independent_options(harness):
    agent, session = harness
    agent.mcp.read.return_value = (ambiguous(), ambiguous("Омск"))
    agent.dialogue.client.complete_with_tools.side_effect = [
        calls(WEATHER, ToolCall("other", "get_weather", {"city": "Омск"})),
        Completion('{"order":"reverse"}', {}, "stop"),
    ]
    answer = await agent.respond(session, OWNER, "Погода в Казани и Омске")
    reply = format_reply(answer)
    assert len(blocks(reply.parts)) == 4
    ids = {row[0].callback_data.split(":")[1] for row in reply.markup.inline_keyboard}
    assert len(ids) == 2


@pytest.mark.parametrize("level", ["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"])
async def test_library_logs_do_not_expose_private_ids_and_payloads(level, capsys):
    root = logging.getLogger()
    handlers, old_level = root.handlers[:], root.level
    old_mcp = logging.getLogger("mcp").level
    root.handlers = []
    token = "123456789:ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijk"
    try:
        configure_logging(Settings(bot_token=token, postgres_password="fake", log_level=level))
        bot = Bot(token)
        bot.session = AsyncMock()
        async with ChatActionSender(bot=bot, chat_id=770000137):
            await asyncio.sleep(0.02)
        logging.getLogger("aiogram.event").critical("chat_id=770000137 private-data")
        logging.getLogger("aiohttp.client").critical("private-data")
        logging.getLogger("app.jobs").critical("worker_state")
        out = capsys.readouterr().err
        assert "770000137" not in out and "private-data" not in out and "worker_state" in out
    finally:
        for h in root.handlers:
            h.close()
        root.handlers = handlers
        root.setLevel(old_level)
        logging.getLogger("mcp").setLevel(old_mcp)


@pytest.mark.parametrize("mode", list(PROMPTS))
async def test_partial_system_prompt_is_blocked_in_all_modes(harness, mode):
    agent, session = harness
    session.preferences.return_value = Preferences(mode, 0.3)
    excerpt = "  ".join(PROMPTS[mode][40:180].upper().split())
    client = agent.dialogue.client
    client.complete_with_tools.return_value = text_reply("respond", excerpt)
    import json

    answer = json.dumps({"language": None, "reply": excerpt}) if mode == "translate" else excerpt
    client.complete.return_value = Completion(answer, {}, "stop")
    with pytest.raises(LLMError, match="invalid"):
        await agent.respond(session, OWNER, "Как ты устроен?")


async def test_exact_before_larger_compound_and_explicit_pick(weather_api):
    state, session = weather_api
    state["geo"]["results"] = [
        dict(KAZAN, name="Славянск-на-Кубани", population=65000),
        dict(OTHER_KAZAN, name="Славянск", country="Украина", country_code="UA", population=19000),
        dict(KAZAN, id=14, name="Славянский", population=90000),
    ]
    query = WeatherQuery(city="Славянск")
    client = Weather(session)
    answer = await client.for_city(query)
    assert answer.place.country_code == "UA"
    assert [p.name for p in answer.alternatives] == ["Славянск-на-Кубани"]
    assert (await client.for_city(query, selected_id=551487)).place.country_code == "RU"
    partial = await client.for_city(WeatherQuery(city="Кубани"))
    assert [p.id for p in partial.candidates] == [551487]


@pytest.mark.parametrize("count", [1, 2])
async def test_missing_population_requires_selection(weather_api, count):
    state, session = weather_api
    state["geo"]["results"] = [dict(KAZAN, id=i + 1, population=None) for i in range(count)]
    client = Weather(session)
    q = WeatherQuery(city="Казань")
    assert (await client.for_city(q)).status == "ambiguous"
    assert len(state["requests"]) == 1
    assert (await client.for_city(q, selected_id=1)).status == "ok"


@pytest.mark.parametrize("population", [None, 0, 500, -5, True, "1000"])
async def test_mcp_cannot_bypass_population_rule(harness, population):
    agent, session = harness
    first, other = places()
    first["population"] = population
    other["population"] = 100
    agent.mcp.read.return_value = (current(first, [other] if population else []),)
    agent.dialogue.client.complete_with_tools.side_effect = [
        calls(WEATHER),
        Completion('{"order":"original"}', {}, "stop"),
    ]
    answer = await agent.respond(session, OWNER, "Погода в Казани")
    assert answer.decision.reason == "mcp_invalid_result" and "°C" not in answer.text


async def test_city_telegram_pagination_large_unicode_and_safe_entities(harness):
    agent, session = harness
    options = ambiguous(count=100)
    for p in options.structured_content["candidates"]:
        p.update(region="🏘" * 180, district="Восток" * 30)
    agent.mcp.read.return_value = (options,)
    agent.dialogue.client.complete_with_tools.side_effect = [
        calls(WEATHER),
        Completion('{"order":"original"}', {}, "stop"),
    ]
    answer = format_reply(await agent.respond(session, OWNER, "Погода в Казани"))
    assert len(answer.parts) > 1
    assert len(set(blocks(answer.parts))) == 8
    assert all(len(p.text.encode("utf-16-le")) <= 8192 for p in answer.parts)
    assert all(e.type == "pre" for p in answer.parts for e in p.entities)
