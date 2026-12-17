"""Проверка формы ответа переводчика. Выбор языка выполняет модель."""

import json
from dataclasses import replace

from app.llm import Completion, LLMError


def _unique_fields(pairs):
    fields = dict(pairs)
    if len(fields) != len(pairs):
        raise ValueError("Duplicate field")
    return fields


def decode_translation(answer: Completion) -> tuple[Completion, str | None]:
    try:
        data = json.loads(answer.text, object_pairs_hook=_unique_fields)
    except (ValueError, RecursionError):
        raise LLMError("invalid") from None
    if not isinstance(data, dict) or data.keys() != {"language", "reply"}:
        raise LLMError("invalid")
    language, reply = data["language"], data["reply"]
    if language is not None and (
        not isinstance(language, str)
        or not 2 <= len(language) <= 40
        or language != language.strip()
        or not language.isprintable()
    ):
        raise LLMError("invalid")
    if not isinstance(reply, str) or not reply.strip() or "\x00" in reply:
        raise LLMError("invalid")
    try:
        reply.encode("utf-8")
    except UnicodeError:
        raise LLMError("invalid") from None
    return replace(answer, text=reply), language
