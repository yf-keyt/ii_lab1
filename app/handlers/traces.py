"""Просмотр технических этапов запроса в личном чате владельца."""

from datetime import UTC
from uuid import UUID

from aiogram import F, Router
from aiogram.filters import Command, CommandObject
from aiogram.types import Message

from app.replies import Reply, deliver_direct
from app.tracing import DB_ERRORS, TraceStore

TRACE_MISSING = "Трасса не найдена."
TRACE_USAGE = "Используйте /trace last или /trace <UUID>."
STATUS = {
    "success": "успех",
    "clarify": "уточнение",
    "not_found": "нет данных",
    "failed": "ошибка",
    "cancelled": "отменено",
}


def _format(rows) -> str:
    first = rows[0]
    started = first["trace_start"].astimezone(UTC)
    lines = [
        f"Трасса {first['trace_id']}",
        f"{started:%d.%m.%Y %H:%M:%S} UTC · {STATUS[first['trace_status']]}",
    ]
    for row in rows:
        part = f"{row['position'] + 1}. {row['component']}/{row['operation']}"
        part += f" · {row['duration_ms']} мс · {STATUS[row['status']]}"
        if row["tool_name"]:
            part += f" · {row['tool_name']}"
        if row["model_name"]:
            counts = [
                str(row[key]) if row[key] is not None else "—"
                for key in ("input_tokens", "output_tokens")
            ]
            part += f" · {row['model_name']} · токены {' / '.join(counts)}"
        if row["error_code"]:
            part += f" · {row['error_code']}"
        lines.append(part)
    return "\n".join(lines)


def create_trace_router(store: TraceStore) -> Router:
    router = Router(name="traces")
    router.message.middleware(deliver_direct)
    router.callback_query.middleware(deliver_direct)
    router.message.filter(F.chat.type == "private", F.from_user, ~F.from_user.is_bot, F.text)

    @router.message(Command("trace"))
    async def trace_command(message: Message, command: CommandObject) -> Reply | None:
        value = (command.args or "last").strip()
        trace_id = None
        if value != "last":
            try:
                trace_id = UUID(value)
                if str(trace_id) != value.lower():
                    raise ValueError
            except ValueError:
                return Reply.text(TRACE_USAGE)
        try:
            rows = await store.read(message.bot.id, message.from_user.id, trace_id)
        except DB_ERRORS:
            return Reply.text("Трассировка сейчас недоступна.")
        if not rows:
            return Reply.text(TRACE_MISSING)
        return Reply.text(_format(rows))

    return router
