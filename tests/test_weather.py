import asyncio
from copy import deepcopy

import aiohttp
import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer
from pydantic import ValidationError

from app import weather as weather_module
from app.tool_contracts import ToolDataError
from app.weather import Weather, WeatherQuery

KAZAN = {
    "id": 551487,
    "population": 1000,
    "name": "Казань",
    "country": "Россия",
    "country_code": "RU",
    "admin1": "Татарстан",
    "feature_code": "PPLA",
    "latitude": 55.79,
    "longitude": 49.12,
}
OTHER_KAZAN = {**KAZAN, "id": 123, "admin1": "Кировская область"}
FORECAST = {
    "timezone": "GMT",
    "utc_offset_seconds": 0,
    "current_units": {
        "time": "iso8601",
        "temperature_2m": "°C",
        "weather_code": "wmo code",
        "wind_speed_10m": "km/h",
    },
    "current": {
        "time": "2026-12-10T17:30",
        "temperature_2m": -7.3,
        "weather_code": 3,
        "wind_speed_10m": 7.8,
    },
}


@pytest.fixture
async def weather_api(monkeypatch):
    state = {
        "geo": {"results": [KAZAN.copy()]},
        "forecast": deepcopy(FORECAST),
        "requests": [],
        "geo_statuses": [],
        "raw": None,
        "delay": 0,
    }

    async def geocode(request):
        state["requests"].append(("geo", dict(request.query)))
        if state["delay"]:
            await asyncio.sleep(state["delay"])
        if state["geo_statuses"]:
            status = state["geo_statuses"].pop(0)
            if status != 200:
                return web.Response(status=status, headers={"Location": "/forecast"})
        if state["raw"] is not None:
            return web.Response(body=state["raw"], content_type="application/json")
        return web.json_response(state["geo"])

    async def forecast(request):
        state["requests"].append(("forecast", dict(request.query)))
        return web.json_response(state["forecast"])

    app = web.Application()
    app.router.add_get("/search", geocode)
    app.router.add_get("/forecast", forecast)
    async with TestServer(app) as server, aiohttp.ClientSession() as session:
        monkeypatch.setattr(weather_module, "GEOCODING_URL", str(server.make_url("/search")))
        monkeypatch.setattr(weather_module, "FORECAST_URL", str(server.make_url("/forecast")))
        yield state, session


async def test_exact_weather_fields_and_units(weather_api):
    state, session = weather_api
    state["geo"]["results"] += [{**KAZAN, "id": 1, "name": "Казанский"}]
    result = await Weather(session).for_city(WeatherQuery(city="  Казань  "))
    assert result.model_dump(mode="json") == {
        "status": "ok",
        "source": "Open-Meteo",
        "alternatives": [],
        "place": {
            "id": 551487,
            "name": "Казань",
            "country": "Россия",
            "country_code": "RU",
            "region": "Татарстан",
            "district": None,
            "population": 1000,
            "latitude": 55.79,
            "longitude": 49.12,
        },
        "temperature_c": -7.3,
        "weather_code": 3,
        "wind_speed": 7.8,
        "wind_unit": "km/h",
        "observed_at": "2026-12-10T17:30:00Z",
        "timezone": "UTC",
    }
    assert state["requests"] == [
        ("geo", {"name": "Казань", "language": "ru", "count": "100"}),
        (
            "forecast",
            {
                "latitude": "55.79",
                "longitude": "49.12",
                "current": "temperature_2m,weather_code,wind_speed_10m",
                "temperature_unit": "celsius",
                "wind_speed_unit": "kmh",
                "timezone": "GMT",
            },
        ),
    ]


async def test_ambiguity_and_explicit_country_region(weather_api):
    state, session = weather_api
    foreign = {**KAZAN, "id": 234, "country": "Другая страна", "country_code": "XX"}
    state["geo"]["results"] = [KAZAN, OTHER_KAZAN, KAZAN, foreign]
    weather = Weather(session)
    result = await weather.for_city(WeatherQuery(city="Казань"))
    assert result.status == "ambiguous"
    assert [(p.id, p.country, p.region) for p in result.candidates] == [
        (551487, "Россия", "Татарстан"),
        (123, "Россия", "Кировская область"),
        (234, "Другая страна", "Татарстан"),
    ]
    assert [name for name, _ in state["requests"]] == ["geo"]
    resolved = await weather.for_city(WeatherQuery(city="Казань, RU, Татарстан"))
    assert resolved.place.id == 551487
    assert state["requests"][-2][1]["countryCode"] == "RU"
    assert state["requests"][-2][1]["language"] == "ru"
    result = await weather.for_city(WeatherQuery(city="Казань, Другая страна"))
    assert result.place.id == 234


@pytest.mark.parametrize(
    "payload",
    [
        {"generationtime_ms": 0.036},
        {"results": []},
        {"results": [{**KAZAN, "feature_code": "STM"}]},
    ],
)
async def test_no_city_never_calls_forecast(weather_api, payload):
    state, session = weather_api
    state["geo"] = payload
    result = await Weather(session).for_city(WeatherQuery(city="Казань"))
    assert result.status == "not_found"
    assert [name for name, _ in state["requests"]] == ["geo"]


@pytest.mark.parametrize(
    "query", ["", "  ", "x" * 101, "Казань,,Татарстан", "Казань, RU, Татарстан, район", "a\x00b"]
)
def test_invalid_city(query):
    with pytest.raises(ValidationError):
        WeatherQuery(city=query)


def test_city_length_after_trim():
    assert len(WeatherQuery(city="  " + "я" * 100 + " ").city) == 100


@pytest.mark.parametrize(
    "payload",
    [
        {},
        {"results": None},
        {"results": [{**KAZAN, "latitude": 91}]},
        {"results": [{**KAZAN, "id": True}]},
        {"results": [KAZAN, {**KAZAN, "latitude": 10}]},
        {"error": True},
    ],
)
async def test_invalid_geocoding_is_distinct_from_no_matches(weather_api, payload):
    state, session = weather_api
    state["geo"] = payload
    with pytest.raises(ToolDataError) as exc:
        await Weather(session).for_city(WeatherQuery(city="Казань"))
    assert exc.value.code == "weather_invalid_response"
    assert len(state["requests"]) == 1


@pytest.mark.parametrize(
    "section,key,value",
    [
        ("current_units", "temperature_2m", "°F"),
        ("current_units", "wind_speed_10m", "mph"),
        ("current", "wind_speed_10m", -1),
        ("current", "weather_code", True),
        ("current", "temperature_2m", "7.4"),
        ("current", "time", "2026-02-29T15:00"),
        ("current", "time", "2026-12-10T15:00+05:00"),
        (None, "utc_offset_seconds", 18000),
    ],
)
async def test_invalid_forecast_is_not_rendered_as_weather(weather_api, section, key, value):
    state, session = weather_api
    forecast = state["forecast"]
    (forecast if section is None else forecast[section])[key] = value
    with pytest.raises(ToolDataError) as exc:
        await Weather(session).for_city(WeatherQuery(city="Казань"))
    assert exc.value.code == "weather_invalid_response"
    assert len(state["requests"]) == 2


@pytest.mark.parametrize("body", [b"{", b'{"value":"' + b"x" * 263_000 + b'"}'])
async def test_malformed_or_oversized_http_body(weather_api, body):
    state, session = weather_api
    state["raw"] = body
    with pytest.raises(ToolDataError) as exc:
        await Weather(session).for_city(WeatherQuery(city="Казань"))
    assert exc.value.code == "weather_invalid_response"
    assert len(state["requests"]) == 1


@pytest.mark.parametrize("statuses,attempts", [([503, 503], 2), ([429], 1), ([302], 1), ([400], 1)])
async def test_reads_have_bounded_retries_and_no_redirects(weather_api, statuses, attempts):
    state, session = weather_api
    state["geo_statuses"] = list(statuses)
    with pytest.raises(ToolDataError) as exc:
        await Weather(session, retry_delay_seconds=0).for_city(WeatherQuery(city="Казань"))
    assert exc.value.code == ("weather_quota" if statuses == [429] else "weather_unavailable")
    assert [name for name, _ in state["requests"]] == ["geo"] * attempts


async def test_transient_weather_error_retries_once_and_can_recover(weather_api):
    state, session = weather_api
    state["geo_statuses"] = [503, 200]
    assert (
        await Weather(session, retry_delay_seconds=0).for_city(WeatherQuery(city="Казань"))
    ).status == "ok"
    assert [name for name, _ in state["requests"]] == ["geo", "geo", "forecast"]


async def test_timeout_has_own_error_code_and_two_attempts(weather_api):
    state, session = weather_api
    state["delay"] = 0.5
    with pytest.raises(ToolDataError) as exc:
        await Weather(session, timeout_seconds=0.1, retry_delay_seconds=0).for_city(
            WeatherQuery(city="Казань")
        )
    assert exc.value.code == "weather_timeout"
    assert [name for name, _ in state["requests"]] == ["geo", "geo"]
