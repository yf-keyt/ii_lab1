"""Геокодирование и текущие погодные данные Open-Meteo."""

import asyncio
import json
import re
import unicodedata
from datetime import UTC, datetime, timedelta
from typing import Annotated, Literal

import aiohttp
from pydantic import (
    AfterValidator,
    BaseModel,
    ConfigDict,
    Field,
    FiniteFloat,
    StringConstraints,
    ValidationError,
)

from app.tool_contracts import ErrorCode, ToolDataError, ToolModel

GEOCODING_URL = "https://geocoding-api.open-meteo.com/v1/search"
FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
SOURCE = "Open-Meteo"
MAX_BODY_BYTES = 262_144
MAX_PLACES = 100
POPULATION_RATIO = 5


def _comparison(value: str | None) -> str:
    return " ".join(unicodedata.normalize("NFKC", value or "").casefold().replace("ё", "е").split())


CITY_ALIASES = {
    alias: canonical
    for canonical, aliases in {
        "Санкт-Петербург": (
            "спб",
            "с.п.б.",
            "с.п.б",
            "с-пб",
            "spb",
            "питер",
            "питере",
            "питера",
            "петербург",
            "петербурге",
            "петербурга",
            "санкт петербург",
            "санкт петербурге",
            "санкт-петербург",
            "санкт-петербурге",
            "санкт-петербурга",
            "ленинград",
        ),
        "Москва": ("мск", "москве", "москвы"),
        "Екатеринбург": ("екб", "екат", "екатеринбурге"),
        "Новосибирск": ("нск", "новосиб", "новосибе", "новосибирске"),
        "Нижний Новгород": ("нн", "нижнем новгороде"),
        "Ростов-на-Дону": ("рнд", "ростов на дону", "ростове-на-дону"),
        "Краснодар": ("крд", "краснодаре"),
        "Владивосток": ("владик", "владике", "владивостоке"),
    }.items()
    for alias in aliases
}


def canonical_city(value: str) -> str:
    name, *parts = (part.strip() for part in value.split(","))
    key = _comparison(name).replace("‑", "-").replace("‐", "-")
    if not parts or _comparison(parts[0]) in {"россия", "ru", "рф", "russia"}:
        name = CITY_ALIASES.get(key, name)
        if parts and _comparison(parts[0]) in {"рф", "russia"}:
            parts[0] = "RU"
    return ", ".join([name, *parts])


def _check_city_parts(value: str) -> str:
    parts = value.split(",")
    if len(parts) > 3 or any(not part.strip() for part in parts) or not value.isprintable():
        raise ValueError("Expected city[, country[, region]]")
    normalized = canonical_city(value)
    if len(normalized) > 100:
        raise ValueError("City too long")
    return normalized


class WeatherQuery(ToolModel):
    city: Annotated[
        str,
        StringConstraints(strip_whitespace=True, min_length=1, max_length=100),
        AfterValidator(_check_city_parts),
    ]


def _label(value: str) -> str:
    if not value.isprintable():
        raise ValueError("Invalid location label")
    return " ".join(value.split())


ProviderLabel = Annotated[
    str,
    StringConstraints(strip_whitespace=True, min_length=1, max_length=200),
    AfterValidator(_label),
]
CountryCode = Annotated[str, StringConstraints(pattern=r"^[A-Z]{2}$")]
Population = Annotated[int, Field(ge=0, le=10_000_000_000)]
LocationID = Annotated[int, Field(gt=0, le=2**63 - 1)]


class PlaceSummary(ToolModel):
    id: LocationID
    name: ProviderLabel
    country: ProviderLabel
    country_code: CountryCode | None
    region: ProviderLabel | None
    district: ProviderLabel | None
    population: Population | None = None
    latitude: FiniteFloat | None = Field(default=None, ge=-90, le=90)
    longitude: FiniteFloat | None = Field(default=None, ge=-180, le=180)

    def matches(self, city: str, *, partial: bool = False) -> bool:
        name, *qualifiers = [_comparison(part) for part in canonical_city(city).split(",")]
        country, region = (qualifiers + ["", ""])[:2]
        return (
            name_match(self.name, name) >= (1 if partial else 2)
            and (
                not country
                or country in {_comparison(self.country), _comparison(self.country_code)}
            )
            and (not region or region == _comparison(self.region))
        )


def name_parts(name: str) -> str:
    return " ".join(re.split(r"[\s‐‑–—-]+", _comparison(name)))


def name_match(name: str, query: str) -> int:
    """Rank exact names before complete components of compound names."""
    target = name_parts(query)
    actual = name_parts(name)
    if actual == target:
        return 2
    return int(bool(target) and f" {target} " in f" {actual} ")


def automatic_choice(places: list[PlaceSummary], city: str) -> bool:
    first, *others = places
    runner_up = max((p.population or 0 for p in others if p.matches(city)), default=0)
    return first.matches(city) and (first.population or 0) > POPULATION_RATIO * runner_up


class WeatherCurrent(ToolModel):
    status: Literal["ok"] = "ok"
    source: Literal["Open-Meteo"] = SOURCE
    place: PlaceSummary
    alternatives: list[PlaceSummary] = Field(default_factory=list, max_length=MAX_PLACES - 1)
    temperature_c: FiniteFloat
    weather_code: int = Field(ge=0, le=99)
    wind_speed: FiniteFloat = Field(ge=0)
    wind_unit: Literal["km/h"] = "km/h"
    observed_at: datetime
    timezone: Literal["UTC"] = "UTC"


class CityNotFound(ToolModel):
    status: Literal["not_found"] = "not_found"
    source: Literal["Open-Meteo"] = SOURCE


class AmbiguousCity(ToolModel):
    status: Literal["ambiguous"] = "ambiguous"
    source: Literal["Open-Meteo"] = SOURCE
    candidates: list[PlaceSummary] = Field(min_length=1, max_length=MAX_PLACES)


class ProviderModel(BaseModel):
    model_config = ConfigDict(strict=True)


class Place(ProviderModel):
    id: LocationID
    population: Population | None = None
    name: ProviderLabel
    country: ProviderLabel | None = None
    country_code: CountryCode | None = None
    admin1: ProviderLabel | None = None
    admin2: ProviderLabel | None = None
    admin3: ProviderLabel | None = None
    feature_code: str | None = None
    latitude: FiniteFloat = Field(ge=-90, le=90)
    longitude: FiniteFloat = Field(ge=-180, le=180)

    def summary(self) -> PlaceSummary:
        country = self.country or self.country_code
        if country is None:
            raise ToolDataError("weather_invalid_response")
        return PlaceSummary(
            id=self.id,
            name=self.name,
            country=country,
            country_code=self.country_code,
            region=self.admin1,
            district=self.admin3 or self.admin2,
            latitude=self.latitude,
            longitude=self.longitude,
            population=self.population,
        )


class GeoResult(ProviderModel):
    results: list[Place] = Field(default_factory=list, max_length=MAX_PLACES)
    generationtime_ms: FiniteFloat | None = Field(default=None, ge=0)


class CurrentUnits(ProviderModel):
    time: Literal["iso8601"]
    temperature_2m: Literal["°C"]
    wind_speed_10m: Literal["km/h"]
    weather_code: Literal["wmo code"]


class Measurements(ProviderModel):
    time: Annotated[
        str, StringConstraints(pattern=r"^[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}")
    ]
    temperature_2m: FiniteFloat
    weather_code: int = Field(ge=0, le=99)
    wind_speed_10m: FiniteFloat = Field(ge=0)


class Forecast(ProviderModel):
    timezone: Literal["GMT", "UTC"]
    utc_offset_seconds: int = Field(ge=0, le=0)
    current: Measurements
    current_units: CurrentUnits


class Weather:
    def __init__(
        self,
        session: aiohttp.ClientSession,
        *,
        timeout_seconds: float = 4,
        retry_delay_seconds: float = 0.25,
    ) -> None:
        self.session = session
        self.timeout = aiohttp.ClientTimeout(total=timeout_seconds)
        self.retry_delay = retry_delay_seconds

    async def _get_json(self, url: str, params: dict[str, str | int | float]) -> dict:
        failure: ErrorCode = "weather_unavailable"
        for attempt in range(2):
            try:
                async with self.session.get(
                    url, params=params, timeout=self.timeout, allow_redirects=False
                ) as response:
                    if response.status == 200:
                        return await self._decode(response)
                    if response.status == 429:
                        raise ToolDataError("weather_quota")
                    if response.status not in {500, 502, 503, 504}:
                        raise ToolDataError("weather_unavailable")
                    failure = "weather_unavailable"
            except TimeoutError:
                failure = "weather_timeout"
            except (aiohttp.ClientConnectionError, aiohttp.ClientPayloadError, OSError):
                failure = "weather_unavailable"
            if attempt == 0:
                await asyncio.sleep(self.retry_delay)
        raise ToolDataError(failure)

    @staticmethod
    async def _decode(response: aiohttp.ClientResponse) -> dict:
        if response.content_type != "application/json":
            raise ToolDataError("weather_invalid_response")
        raw = bytearray()
        async for chunk in response.content.iter_chunked(8192):
            raw.extend(chunk)
            if len(raw) > MAX_BODY_BYTES:
                raise ToolDataError("weather_invalid_response")
        try:
            data = json.loads(raw)
        except (ValueError, RecursionError):
            raise ToolDataError("weather_invalid_response") from None
        if not isinstance(data, dict) or data.get("error"):
            raise ToolDataError("weather_invalid_response")
        return data

    async def resolve(self, query: WeatherQuery, *, selected_id: int | None = None) -> list[Place]:
        city, *qualifiers = (part.strip() for part in query.city.split(","))
        country, region = (qualifiers + ["", ""])[:2]
        country_code = country.upper() if re.fullmatch(r"[a-zA-Z]{2}", country) else None
        localized_hint = region or (country if country_code is None else "") or city
        language = "ru" if re.search(r"[А-Яа-яЁё]", localized_hint) else "en"
        params = {"name": city, "count": MAX_PLACES, "language": language}
        if country_code is not None:
            params["countryCode"] = country_code

        payload = await self._get_json(GEOCODING_URL, params)
        try:
            result = GeoResult.model_validate(payload)
        except ValidationError:
            raise ToolDataError("weather_invalid_response") from None
        if "results" not in payload and result.generationtime_ms is None:
            raise ToolDataError("weather_invalid_response")

        candidates = {}
        for place in result.results:
            if place.feature_code and not place.feature_code.startswith("P"):
                continue
            if country and _comparison(country) not in {
                _comparison(place.country),
                _comparison(place.country_code),
            }:
                continue
            if region and _comparison(region) != _comparison(place.admin1):
                continue
            if place.id in candidates and candidates[place.id] != place:
                raise ToolDataError("weather_invalid_response")
            candidates[place.id] = place

        matches = [p for p in candidates.values() if name_match(p.name, city)]
        if selected_id is not None:
            return [place for place in matches if place.id == selected_id]
        return sorted(matches, key=lambda p: (-name_match(p.name, city), -(p.population or 0)))

    async def current(self, place: Place) -> WeatherCurrent:
        payload = await self._get_json(
            FORECAST_URL,
            {
                "latitude": place.latitude,
                "longitude": place.longitude,
                "current": "temperature_2m,weather_code,wind_speed_10m",
                "temperature_unit": "celsius",
                "wind_speed_unit": "kmh",
                "timezone": "GMT",
            },
        )
        try:
            forecast = Forecast.model_validate(payload)
            measured = forecast.current
            observed_at = datetime.fromisoformat(measured.time)
            if observed_at.tzinfo is None:
                observed_at = observed_at.replace(tzinfo=UTC)
            if observed_at.utcoffset() != timedelta(0):
                raise ValueError("The response timestamp must be UTC")
        except (ValidationError, ValueError):
            raise ToolDataError("weather_invalid_response") from None
        return WeatherCurrent(
            place=place.summary(),
            temperature_c=measured.temperature_2m,
            weather_code=measured.weather_code,
            wind_speed=measured.wind_speed_10m,
            observed_at=observed_at.astimezone(UTC),
        )

    async def for_city(
        self, query: WeatherQuery, *, selected_id: int | None = None
    ) -> WeatherCurrent | CityNotFound | AmbiguousCity:
        matches = await self.resolve(query, selected_id=selected_id)
        if not matches:
            return CityNotFound()
        if selected_id is not None:
            return await self.current(matches[0])
        options = [place.summary() for place in matches]
        if not automatic_choice(options, query.city):
            return AmbiguousCity(candidates=options)
        forecast = await self.current(matches[0])
        return forecast.model_copy(update={"alternatives": options[1:]})
