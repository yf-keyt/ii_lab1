"""Геокодирование и текущие погодные данные Open-Meteo."""

import asyncio
import json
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


def _check_city_parts(value: str) -> str:
    parts = value.split(",")
    if len(parts) > 3 or any(not part.strip() for part in parts) or not value.isprintable():
        raise ValueError("Expected city[, country[, region]]")
    return value


class WeatherQuery(ToolModel):
    city: Annotated[
        str,
        StringConstraints(strip_whitespace=True, min_length=1, max_length=100),
        AfterValidator(_check_city_parts),
    ]


class PlaceSummary(ToolModel):
    id: int = Field(gt=0)
    name: str
    country: str
    country_code: str | None
    region: str | None
    district: str | None


class ConfirmedPlace(ToolModel, frozen=True):
    id: int = Field(gt=0)
    label: str = Field(min_length=1, max_length=640)
    latitude: FiniteFloat = Field(ge=-90, le=90)
    longitude: FiniteFloat = Field(ge=-180, le=180)


class WeatherCurrent(ToolModel):
    status: Literal["ok"] = "ok"
    source: Literal["Open-Meteo"] = SOURCE
    place: PlaceSummary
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
    candidates: list[PlaceSummary] = Field(min_length=2, max_length=MAX_PLACES)


class ProviderModel(BaseModel):
    model_config = ConfigDict(strict=True)


ProviderLabel = Annotated[
    str, StringConstraints(strip_whitespace=True, min_length=1, max_length=200)
]
CountryCode = Annotated[str, StringConstraints(pattern=r"^[A-Z]{2}$")]


class Place(ProviderModel):
    id: int = Field(gt=0)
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


def _comparison(value: str | None) -> str:
    return " ".join(unicodedata.normalize("NFKC", value or "").casefold().replace("ё", "е").split())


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

    async def find_places(self, query: WeatherQuery) -> list[Place]:
        city, *qualifiers = (part.strip() for part in query.city.split(","))
        country, region = (qualifiers + ["", ""])[:2]
        country_code = (
            country.upper()
            if len(country) == 2 and country.isascii() and country.isalpha()
            else None
        )
        localized_hint = region or (country if country_code is None else "") or city
        language = (
            "ru" if any("CYRILLIC" in unicodedata.name(c, "") for c in localized_hint) else "en"
        )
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

        exact = [
            place for place in candidates.values() if _comparison(place.name) == _comparison(city)
        ]
        return exact or list(candidates.values())

    async def resolve(
        self, query: WeatherQuery, *, selected_id: int | None = None
    ) -> Place | CityNotFound | AmbiguousCity:
        matches = await self.find_places(query)
        if selected_id is not None:
            return next((place for place in matches if place.id == selected_id), CityNotFound())
        if not matches:
            return CityNotFound()
        if len(matches) > 1:
            return AmbiguousCity(candidates=[place.summary() for place in matches])
        return matches[0]

    async def current(self, place: Place) -> WeatherCurrent:
        return await self._current(place.summary(), place.latitude, place.longitude)

    async def for_confirmed(self, place: ConfirmedPlace) -> WeatherCurrent:
        summary = PlaceSummary(
            id=place.id, name=place.label, country="", country_code=None, region=None, district=None
        )
        return await self._current(summary, place.latitude, place.longitude)

    async def _current(
        self, place: PlaceSummary, latitude: float, longitude: float
    ) -> WeatherCurrent:
        payload = await self._get_json(
            FORECAST_URL,
            {
                "latitude": latitude,
                "longitude": longitude,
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
            place=place,
            temperature_c=measured.temperature_2m,
            weather_code=measured.weather_code,
            wind_speed=measured.wind_speed_10m,
            observed_at=observed_at.astimezone(UTC),
        )

    async def for_city(
        self, query: WeatherQuery, *, selected_id: int | None = None
    ) -> WeatherCurrent | CityNotFound | AmbiguousCity:
        place = await self.resolve(query, selected_id=selected_id)
        if isinstance(place, Place):
            return await self.current(place)
        return place
