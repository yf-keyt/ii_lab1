"""Подтверждённые предпочтения сводки и адрес из личного Telegram-обновления."""

from dataclasses import dataclass
from datetime import datetime
from typing import Literal
from uuid import UUID, uuid4

import asyncpg

from app.reminder_time import zone_for
from app.tool_contracts import ToolDataError
from app.weather import Place, Weather, WeatherQuery

MAX_CITY_CHOICES = 8
PreferenceStatus = Literal["enabled", "disabled", "city_required", "timezone_required", "missing"]


@dataclass(frozen=True)
class Destination:
    bot_id: int
    actor_id: int
    chat_id: int

    @property
    def key(self) -> tuple[int, int, int]:
        return self.bot_id, self.actor_id, self.chat_id


@dataclass(frozen=True)
class CityOffer:
    id: UUID
    labels: tuple[str, ...]


def _label(place: Place) -> str:
    info = place.summary()
    return ", ".join(
        part[:96] for part in (info.name, info.country, info.region, info.district) if part
    )


class Notifications:
    def __init__(self, pool: asyncpg.Pool, weather: Weather):
        self.pool = pool
        self.weather = weather

    async def observe(self, target: Destination, observed_at: datetime, update_id: int) -> None:
        async with self.pool.acquire() as connection, connection.transaction():
            await connection.execute(
                "INSERT INTO assistant_users (user_id) VALUES ($1) ON CONFLICT DO NOTHING",
                target.actor_id,
            )
            await connection.execute(
                """
                INSERT INTO notification_preferences
                    (bot_id, actor_id, destination_chat_id, destination_observed_at,
                     destination_update_id)
                VALUES ($1,$2,$3,$4,$5)
                ON CONFLICT (bot_id, actor_id) DO UPDATE SET
                    destination_chat_id = excluded.destination_chat_id,
                    destination_observed_at = excluded.destination_observed_at,
                    destination_update_id = excluded.destination_update_id,
                    briefing_revision = notification_preferences.briefing_revision +
                        (notification_preferences.destination_chat_id <>
                            excluded.destination_chat_id)::int
                WHERE (excluded.destination_observed_at, excluded.destination_update_id) >
                    (notification_preferences.destination_observed_at,
                     notification_preferences.destination_update_id)
                """,
                *target.key,
                observed_at,
                update_id,
            )

    async def offer_city(self, target: Destination, query: WeatherQuery) -> CityOffer | None:
        identifier = uuid4()
        created = await self.pool.fetchval(
            """
            INSERT INTO notification_city_choices
                (id, bot_id, actor_id, destination_chat_id, query, expires_at)
            SELECT $4, bot_id, actor_id, destination_chat_id, $5,
                clock_timestamp() + interval '5 minutes'
            FROM notification_preferences
            WHERE bot_id = $1 AND actor_id = $2 AND destination_chat_id = $3
            ON CONFLICT (bot_id, actor_id) DO UPDATE SET
                id = excluded.id, query = excluded.query, expires_at = excluded.expires_at,
                destination_chat_id = excluded.destination_chat_id,
                place_ids = '{}', place_labels = '{}'
            RETURNING id
            """,
            *target.key,
            identifier,
            query.city,
        )
        if created is None:
            raise ToolDataError("confirmation_denied")
        places = (await self.weather.find_places(query))[:MAX_CITY_CHOICES]
        if not places:
            await self.pool.execute(
                "DELETE FROM notification_city_choices WHERE id = $1", identifier
            )
            return None
        labels = tuple(_label(place) for place in places)
        published = await self.pool.fetchval(
            """
            UPDATE notification_city_choices AS c SET place_ids = $5, place_labels = $6
            FROM notification_preferences AS p
            WHERE c.bot_id = $1 AND c.actor_id = $2 AND c.destination_chat_id = $3 AND c.id = $4
                AND c.expires_at > clock_timestamp()
                AND (p.bot_id, p.actor_id, p.destination_chat_id) =
                    (c.bot_id, c.actor_id, c.destination_chat_id)
            RETURNING c.id
            """,
            *target.key,
            identifier,
            [place.id for place in places],
            list(labels),
        )
        if published is None:
            raise ToolDataError("confirmation_denied")
        return CityOffer(identifier, labels)

    async def confirm_city(self, target: Destination, identifier: UUID, index: int) -> str | None:
        if not 1 <= index <= MAX_CITY_CHOICES:
            return None
        choice = await self.pool.fetchrow(
            """
            SELECT c.query, c.place_ids[$5::int] AS place_id, c.place_labels[$5::int] AS label
            FROM notification_city_choices c JOIN notification_preferences p
                USING (bot_id, actor_id, destination_chat_id)
            WHERE c.bot_id = $1 AND c.actor_id = $2 AND c.destination_chat_id = $3
                AND c.id = $4 AND c.expires_at > clock_timestamp()
                AND $5::int <= cardinality(c.place_ids)
            """,
            *target.key,
            identifier,
            index,
        )
        if choice is None:
            return None
        place = await self.weather.resolve(
            WeatherQuery(city=choice["query"]), selected_id=choice["place_id"]
        )
        if (
            not isinstance(place, Place)
            or place.id != choice["place_id"]
            or _label(place) != choice["label"]
        ):
            return None
        async with self.pool.acquire() as connection, connection.transaction():
            # Lock preferences before taking the selection to serialize delivery changes.
            if not await connection.fetchval(
                """
                SELECT true FROM notification_preferences
                WHERE bot_id = $1 AND actor_id = $2 AND destination_chat_id = $3
                FOR UPDATE
                """,
                *target.key,
            ):
                return None
            consumed = await connection.fetchval(
                """
                DELETE FROM notification_city_choices
                WHERE bot_id = $1 AND actor_id = $2 AND destination_chat_id = $3 AND id = $4
                    AND expires_at > clock_timestamp() AND place_ids[$5::int] = $6
                RETURNING id
                """,
                *target.key,
                identifier,
                index,
                place.id,
            )
            if consumed is None:
                return None
            return await connection.fetchval(
                """
                UPDATE notification_preferences
                SET city_id = $4, city_label = $5, latitude = $6, longitude = $7,
                    briefing_revision = briefing_revision +
                        ((city_id, latitude, longitude) IS DISTINCT FROM ($4, $6, $7))::int
                WHERE bot_id = $1 AND actor_id = $2 AND destination_chat_id = $3
                RETURNING city_label
                """,
                *target.key,
                place.id,
                choice["label"],
                place.latitude,
                place.longitude,
            )

    async def preferences(self, target: Destination):
        return await self.pool.fetchrow(
            """
            SELECT u.timezone, p.city_label, p.briefing_enabled_at IS NOT NULL AS enabled
            FROM notification_preferences p JOIN assistant_users u ON u.user_id = p.actor_id
            WHERE p.bot_id = $1 AND p.actor_id = $2 AND p.destination_chat_id = $3
            """,
            *target.key,
        )

    async def prune_choices(self) -> None:
        await self.pool.execute(
            """
            DELETE FROM notification_city_choices WHERE id IN (
                SELECT id FROM notification_city_choices WHERE expires_at <= clock_timestamp()
                ORDER BY expires_at, id LIMIT 1000 FOR UPDATE SKIP LOCKED
            )
            """
        )

    async def set_briefing(self, target: Destination, enabled: bool) -> PreferenceStatus:
        async with self.pool.acquire() as connection, connection.transaction():
            row = await connection.fetchrow(
                """
                SELECT u.timezone, p.city_id, p.briefing_enabled_at IS NOT NULL AS enabled
                FROM notification_preferences p JOIN assistant_users u ON u.user_id = p.actor_id
                WHERE p.bot_id = $1 AND p.actor_id = $2 AND p.destination_chat_id = $3
                FOR UPDATE OF p
                """,
                *target.key,
            )
            if row is None:
                return "missing"
            if enabled:
                if row["city_id"] is None:
                    return "city_required"
                try:
                    zone_for(row["timezone"] or "")
                except ToolDataError:
                    return "timezone_required"
            if row["enabled"] != enabled:
                await connection.execute(
                    """
                    UPDATE notification_preferences
                    SET briefing_enabled_at = CASE WHEN $4 THEN clock_timestamp() END,
                        briefing_revision = briefing_revision + 1
                    WHERE bot_id = $1 AND actor_id = $2 AND destination_chat_id = $3
                    """,
                    *target.key,
                    enabled,
                )
            return "enabled" if enabled else "disabled"
