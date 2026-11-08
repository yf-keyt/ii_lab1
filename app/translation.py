ALIASES = {
    "en": "английский",
    "english": "английский",
    "английский": "английский",
    "ru": "русский",
    "russian": "русский",
    "русский": "русский",
    "de": "немецкий",
    "german": "немецкий",
    "немецкий": "немецкий",
    "fr": "французский",
    "french": "французский",
    "французский": "французский",
    "es": "испанский",
    "spanish": "испанский",
    "испанский": "испанский",
}


class TranslationLanguageError(ValueError):
    pass


def normalize_language(value: str) -> str:
    value = " ".join(value.strip().casefold().split())
    if not 2 <= len(value) <= 40 or not all(c.isalpha() or c in " -" for c in value):
        raise TranslationLanguageError("Укажите название языка или код, например: /translate en.")
    return ALIASES.get(value, value)


def translation_request(text: str, configured: str | None) -> tuple[str, str]:
    heading, separator, body = text.partition(":")
    heading = heading.strip().casefold()
    prefix = next((p for p in ("переведи на ", "на ") if heading.startswith(p)), None)
    if separator and prefix:
        language = normalize_language(heading[len(prefix) :])
        text = body.lstrip()
    else:
        language = configured
    if not language:
        raise TranslationLanguageError(
            "На какой язык перевести? Укажите /translate en и повторите текст "
            "или отправьте «На английский: ваш текст»."
        )
    if not text.strip():
        raise TranslationLanguageError(
            "После указания языка отправьте непустой текст для перевода."
        )
    return language, text
