"""Проверка текстового ответа перед выдачей и сохранением в историю."""

import re
import unicodedata

from app.llm import LLMError

_WORD = re.compile(r"[^\W_]+")
_MIN_PROTECTED_WORDS = 8


def _words(value: str) -> list[str]:
    return _WORD.findall(unicodedata.normalize("NFKC", value).casefold())


def validate_public_text(value: str, *instructions: str) -> str:
    if not value.strip() or "\x00" in value:
        raise LLMError("invalid")
    try:
        value.encode("utf-8")
    except UnicodeError:
        raise LLMError("invalid") from None
    words = _words(value)
    segments = {
        tuple(words[offset : offset + _MIN_PROTECTED_WORDS])
        for offset in range(len(words) - _MIN_PROTECTED_WORDS + 1)
    }
    for instruction in instructions:
        if instruction and instruction in value:
            raise LLMError("invalid")
        protected = _words(instruction)
        if any(
            tuple(protected[offset : offset + _MIN_PROTECTED_WORDS]) in segments
            for offset in range(len(protected) - _MIN_PROTECTED_WORDS + 1)
        ):
            raise LLMError("invalid")
    return value
