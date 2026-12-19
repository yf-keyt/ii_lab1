"""Restrictions on unsupported claims. Tool selection stays with the LLM."""

import unicodedata


def _normalized(text: str) -> str:
    return unicodedata.normalize("NFKC", text).casefold().replace("ё", "е")


def _words(text: str) -> list[str]:
    value = _normalized(text)
    return "".join(c if c.isalnum() else " " for c in value).split()


def grounded_subject(subject: str, *messages: str) -> bool:
    """Keep punctuation in values such as amounts, signed numbers and code."""
    task = " ".join(_normalized(subject).split()).strip(" .!?")
    if not task:
        return False
    for message in messages:
        source = " ".join(_normalized(message).split())
        before, match, after = source.partition(task)
        if match and not before[-1:].isalnum() and not after[:1].isalnum():
            return True
    return False


def discussion(text: str) -> bool:
    """Quotation, translation, and programming tasks have no tool authority."""
    words = _words(text)
    start = " ".join(words[:4])
    if start.startswith(("переведи ", "перевести ", "translate ", "приведи пример ")):
        return True
    if "заодно" in words:
        return False
    return start.startswith(
        (
            "что такое ",
            "объясни как ",
            "как работает ",
            "как реализовать ",
            "напиши код ",
        )
    )


def requested_services(text: str) -> set[str]:
    """Conservative veto on unverified replies. These rules never initiate a call."""
    if discussion(text):
        return set()
    words = _words(text)
    terms = set(words)
    phrase = " ".join(words)
    if any(w.startswith(("напомн", "напомина", "оповести", "remind")) for w in words):
        return {"add_reminder"}
    services = set()
    if (
        any(
            w.startswith(("погод", "зонт", "дожд", "осадк", "снег", "weather", "rain", "umbrella"))
            for w in words
        )
        or ("температур" in phrase or "градус" in phrase or "прогноз" in phrase)
        and bool(
            terms
            & {
                "воздуха",
                "сейчас",
                "сегодня",
                "улице",
                "городе",
                "завтра",
                "сколько",
                "там",
                "какая",
                "какой",
                "ветра",
                "здесь",
            }
        )
    ):
        services.add("get_weather")
    if terms & {"пары", "пара", "пар", "парах", "classes", "schedule"} or any(
        w.startswith(("расписани", "заняти", "лекци", "семинар", "урок")) for w in words
    ):
        services.add("get_schedule")
    return services


def reminder_requested(text: str) -> bool:
    words = _words(text)
    if discussion(text) or not words:
        return False
    if any(w in {"отмени", "отмена", "забудь", "cancel", "never", "not"} for w in words):
        return False
    if words[0] in {"как", "зачем", "почему", "когда", "что", "how"}:
        return False
    actions = {"напомни", "напомните", "оповести", "remind"}
    if any(w.startswith("напоминани") for w in words):
        actions.update({"создай", "поставь", "установи", "добавь", "запланируй"})
    if "можешь" in words or "прошу" in words:
        actions.add("напомнить")
    for index, word in enumerate(words):
        if word in actions:
            return "не" not in words[:index]
    return False


def unsupported_claim(message: str) -> bool:
    """Reject unsolicited operation receipts and data presented as current facts."""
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
    if "°" in message and any(w.isdecimal() for w in words):
        return True
    facts = requested_services(message)
    timed = ":" in message and any(w.isdecimal() for w in words)
    return bool(
        facts
        and (
            timed
            or set(words)
            & {
                "нет",
                "сейчас",
                "сегодня",
                "завтра",
                "now",
                "current",
                "today",
                "tomorrow",
            }
        )
    )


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


def starts_new_request(text: str, *, awaiting_subject: bool = False) -> bool:
    words = _words(text)
    services = requested_services(text)
    return bool(words) and (
        (bool(services) and not awaiting_subject)
        or "add_reminder" in services
        or (bool(services) and text.rstrip().endswith("?"))
        or discussion(text)
        or words[0]
        in {
            "объясни",
            "расскажи",
            "напиши",
            "сравни",
            "реши",
            "покажи",
            "почему",
            "как",
            "что",
            "какая",
            "какие",
            "кто",
        }
    )
