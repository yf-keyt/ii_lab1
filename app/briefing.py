"""Подготовка ежедневной сводки из проверенных источников."""

import asyncio
import logging
from collections.abc import Awaitable, Callable
from dataclasses import dataclass

import asyncpg

from app.agent_mcp import MCPTools
from app.outbound import BriefingSeed
from app.reminder_time import zone_for
from app.schedule import LocalDaySchedule
from app.specialists import KnowledgeSpecialist, LifestyleSpecialist, ScheduleSpecialist
from app.tool_contracts import ToolDataError

logger = logging.getLogger(__name__)
SOURCE_TIMEOUT = 4
TOTAL_TIMEOUT = 10
SECTION_LIMIT = 6


@dataclass(frozen=True)
class Section[T]:
    value: T | None = None
    error: str | None = None


def _clip(value: str, limit: int) -> str:
    encoded = value.encode("utf-16-le")
    if len(encoded) <= limit * 2:
        return value
    return encoded[: (limit - 1) * 2].decode("utf-16-le", errors="ignore").rstrip() + "…"


def _lesson_topic(value: LocalDaySchedule | None, seed: BriefingSeed) -> str | None:
    if value is None or not value.lessons:
        return None
    upcoming = (lesson for lesson in value.lessons if lesson.end > seed.prepared_at)
    return next(upcoming, value.lessons[-1]).title


async def _fetch[T](source: str, action: Callable[[], Awaitable[T]], deadline: float) -> Section[T]:
    remaining = deadline - asyncio.get_running_loop().time()
    if remaining <= 0:
        return Section(error="Истёк лимит ожидания.")
    try:
        async with asyncio.timeout(min(SOURCE_TIMEOUT, remaining)):
            value = await action()
            return Section(value=value) if value is not None else Section(error="Данных нет.")
    except TimeoutError:
        logger.info("briefing_source_unavailable source=%s code=timeout", source)
        return Section(error="Истёк лимит ожидания.")
    except ToolDataError as exc:
        logger.info("briefing_source_unavailable source=%s code=%s", source, exc.code)
        return Section(error=str(exc))
    except Exception:
        logger.warning("briefing_source_unavailable source=%s code=unavailable", source)
        return Section(error="Источник временно недоступен.")


class DailyBriefing:
    def __init__(
        self,
        pool: asyncpg.Pool,
        mcp: MCPTools,
        schedule: ScheduleSpecialist,
        knowledge: KnowledgeSpecialist,
    ):
        self.pool = pool
        self.mcp = mcp
        self.schedule = schedule
        self.knowledge = knowledge

    async def _reminders(self, seed: BriefingSeed):
        return await self.pool.fetch(
            """
            SELECT r.text, r.remind_at FROM reminders r JOIN pending_reminders p
                ON p.id = r.action_id AND p.owner_id = r.owner_id
            WHERE p.bot_id = $1 AND r.owner_id = $2 AND p.state = 'completed'
                AND r.remind_at >= $3 AND r.remind_at < $4
            ORDER BY r.remind_at, r.id LIMIT $5
            """,
            seed.bot_id,
            seed.actor_id,
            seed.window.start,
            seed.window.end,
            SECTION_LIMIT + 1,
        )

    async def build(self, seed: BriefingSeed) -> str:
        window = seed.window
        deadline = asyncio.get_running_loop().time() + TOTAL_TIMEOUT

        async def focus_after(schedule_task):
            section = await schedule_task
            return await _fetch(
                "materials",
                lambda: self.knowledge.briefing_focus(
                    _lesson_topic(section.value, seed), window.date
                ),
                deadline,
            )

        async with asyncio.TaskGroup() as tasks:
            schedule = tasks.create_task(
                _fetch(
                    "schedule",
                    lambda: self.schedule.briefing_day(window.date, window.timezone),
                    deadline,
                )
            )
            weather = tasks.create_task(
                _fetch(
                    "weather",
                    lambda: LifestyleSpecialist.briefing_weather(self.mcp, seed.place),
                    deadline,
                )
            )
            reminders = tasks.create_task(
                _fetch("reminders", lambda: self._reminders(seed), deadline)
            )
            focus = tasks.create_task(focus_after(schedule))

        zone = zone_for(window.timezone)
        prepared = seed.prepared_at.astimezone(zone)
        day = schedule.result()
        if day.error:
            classes = f"Расписание недоступно. {day.error}"
        elif not day.value.lessons:
            classes = f"Занятий нет. Источник: {day.value.source}."
        else:
            lines = [
                f"{item.start.astimezone(zone):%H:%M}–{item.end.astimezone(zone):%H:%M} "
                f"{_clip(item.title, 90)} · {_clip(item.location, 60)}"
                for item in day.value.lessons[:SECTION_LIMIT]
            ]
            if len(day.value.lessons) > SECTION_LIMIT:
                lines.append(f"Ещё занятий: {len(day.value.lessons) - SECTION_LIMIT}.")
            lines.append(f"Источник: {day.value.source}.")
            classes = "\n".join(lines)
        items = reminders.result()
        if items.error:
            reminder_text = f"Не удалось получить напоминания. {items.error}"
        elif not items.value:
            reminder_text = "На этот день напоминаний нет."
        else:
            lines = [
                f"{row['remind_at'].astimezone(zone):%H:%M} "
                f"{_clip(' '.join(row['text'].split()), 110)}"
                for row in items.value[:SECTION_LIMIT]
            ]
            if len(items.value) > SECTION_LIMIT:
                lines.append("Есть и другие напоминания.")
            reminder_text = "\n".join(lines)

        current = weather.result()
        weather_text = (
            f"Погода недоступна. {current.error}"
            if current.error
            else LifestyleSpecialist.render(current.value, advise=False)
        )
        material = focus.result()
        if material.error:
            focus_text = f"Учебные материалы недоступны. {material.error}"
        else:
            reference = material.value
            focus_text = (
                f"Повторите «{reference.title}». {_clip(reference.excerpt, 440)}\n"
                f"Источник: {reference.source}"
            )
        return "\n\n".join(
            [
                f"Ежедневная сводка · {window.date:%d.%m.%Y}\n"
                f"Подготовлено в {prepared:%H:%M %z} ({window.timezone})",
                f"Занятия\n{_clip(classes, 1080)}",
                f"Напоминания\n{_clip(reminder_text, 900)}",
                f"Погода\n{_clip(weather_text, 625)}",
                f"Учебный фокус\n{focus_text}",
            ]
        )
