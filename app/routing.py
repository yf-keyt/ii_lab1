"""Policy for unverified text. Only MCP results can supply operational answers."""

import unicodedata


def _words(text: str) -> list[str]:
    value = unicodedata.normalize("NFKC", text).casefold().replace("ё", "е")
    return "".join(c if c.isalnum() else " " for c in value).split()


def discussion(text: str) -> bool:
    """A quotation or a programming question need not invoke any service."""
    start = " ".join(_words(text)[:4])
    return start.startswith(
        (
            "переведи ",
            "перевести ",
            "translate ",
            "приведи пример ",
            "что такое ",
            "объясни как ",
            "как работает ",
            "как реализовать ",
            "напиши код ",
        )
    )


def requested_service(text: str) -> str | None:
    """A conservative veto on plain answers, not a way to invoke a tool."""
    if discussion(text):
        return None
    words = _words(text)
    if any(w.startswith(("напомн", "напоминан", "remind")) for w in words):
        return "add_reminder"
    if any(
        w.startswith(
            (
                "погод",
                "градус",
                "зонт",
                "дожд",
                "осадк",
                "прогноз",
                "температур",
                "weather",
                "rain",
                "umbrella",
            )
        )
        for w in words
    ):
        return "get_weather"
    if any(
        w in {"пары", "пара", "пар", "пару", "парах", "classes", "class", "schedule"}
        or w.startswith(("расписани", "заняти", "лекци", "семинар", "урок"))
        for w in words
    ):
        return "get_schedule"
    return None


def unsupported_claim(message: str) -> bool:
    """Reject unsolicited operation receipts even for unrelated user input."""
    words = _words(message)
    if any(w.startswith(("напомню", "напомним")) for w in words):
        return True
    reminder = any(w.startswith(("напоминан", "reminder")) for w in words)
    receipt = any(
        w.startswith(
            (
                "создан",
                "сохран",
                "добав",
                "запис",
                "постав",
                "установ",
                "запланир",
                "created",
                "saved",
                "scheduled",
                "set",
            )
        )
        for w in words
    )
    if reminder and receipt:
        return True
    if "°" in message and any(w in {"сейчас", "сегодня", "now", "current"} for w in words):
        return True
    return False


def cancellation(text: str) -> bool:
    return " ".join(_words(text)) in {
        "отмена",
        "отмени",
        "не надо",
        "уже не надо",
        "не нужно",
        "отбой",
        "cancel",
    }


def starts_new_request(text: str) -> bool:
    words = _words(text)
    return bool(words) and (
        requested_service(text) is not None
        or discussion(text)
        or words[0] in {"объясни", "расскажи", "напиши", "сравни", "реши", "покажи", "почему"}
        or text.rstrip().endswith("?")
    )
