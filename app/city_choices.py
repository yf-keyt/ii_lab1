"""Weather choices are bound to provider IDs, never to LLM-provided coordinates."""

from collections import Counter
from dataclasses import dataclass
from uuid import UUID

from app.weather import PlaceSummary

PAGE_SIZE = 8
COPY_PREFIX = "Погода · "
EXPIRED = "Выбор недоступен. Запросите погоду снова."


@dataclass(frozen=True)
class WeatherSelection:
    id: UUID
    labels: tuple[str, ...]
    offset: int = 0


def place_label(place: PlaceSummary) -> str:
    fields = (place.name, place.country, place.region, place.district)
    return ", ".join(dict.fromkeys(x for x in fields if x))


def option_labels(places: list[PlaceSummary]) -> tuple[str, ...]:
    names = [place_label(p) for p in places]
    duplicates = Counter(names)
    labels = []
    for p, name in zip(places, names, strict=True):
        if duplicates[name] > 1 and p.latitude is not None and p.longitude is not None:
            name += f" · {p.latitude:.5f}°, {p.longitude:.5f}°"
        if p.population:
            name += f" · {p.population:,} чел.".replace(",", " ")
        labels.append(name)
    counts = Counter(labels)
    return tuple(
        f"{name} · вариант {i}" if counts[name] > 1 else name for i, name in enumerate(labels, 1)
    )


def audit_place(p: PlaceSummary, *, name_only=False) -> str:
    # Only structured geographic fields, no raw tool argument or coordinates.
    parts = []
    for value in (p.name,) if name_only else (p.name, p.region, p.country):
        if value and all(c.isalpha() or c in " .-’'‑" for c in value) and value not in parts:
            parts.append(value)
    return ", ".join(parts)[:135] or "город"
