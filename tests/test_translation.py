import pytest
from test_lab1 import harness as shared_harness

from app.translation import TranslationLanguageError, normalize_language, translation_request

harness = shared_harness


@pytest.mark.parametrize("value", ["en", "English", "английский"])
def test_aliases(value):
    assert normalize_language(value) == "английский"


def test_arbitrary_language_names_and_invalid_input():
    assert normalize_language("японский") == "японский"
    with pytest.raises(TranslationLanguageError):
        normalize_language("en\n<script>")


async def test_missing_language_never_calls_model(harness):
    send, repository, client, _ = harness
    await send("/translate")
    response = await send("Some text")
    assert response[0].startswith("На какой язык перевести?")
    client.complete.assert_not_awaited()
    assert repository.users[41].turns == []


async def test_command_language_and_explicit_prefix_override(harness):
    send, repository, client, _ = harness
    await send("/translate en")
    await send("Привет")
    assert client.complete.call_args.args[0][-1]["content"] == (
        "Целевой язык: английский\nТекст для перевода:\nПривет"
    )
    await send("На немецкий: Hello")
    assert repository.users[41].translation_language == "немецкий"
    messages = client.complete.call_args.args[0]
    assert len(messages) == 2
    assert messages[-1]["content"].endswith("Hello")
    await send("/reset")
    assert repository.users[41].translation_language == "немецкий"
    await send("/translate fr", 42)
    assert repository.users[41].translation_language == "немецкий"


def test_prefix_requires_nonempty_text():
    with pytest.raises(TranslationLanguageError):
        translation_request("На английский:   ", None)
