import pytest
from test_lab1 import harness as shared_harness
from test_lab1 import translation_answer

from app.context import Turn
from app.handlers.assistant import ERRORS
from app.llm import Completion, LLMError
from app.prompts import PROMPTS
from app.translation import decode_translation

harness = shared_harness


async def test_free_form_translation_is_interpreted_by_model(harness):
    send, _, client, _ = harness
    await send("/translate")
    text = "Как по-португальски сказать «доброе утро»?"
    client.complete.return_value = Completion(
        '{"language":"португальский","reply":"Bom dia!"}', {}, "stop"
    )
    assert await send(text) == ["Bom dia!"]
    assert client.complete.await_count == 1
    assert client.complete.call_args.args[0][-1]["content"] == text

    assert client.complete.call_args.kwargs == {"json_mode": True}


@pytest.mark.parametrize("followup", ["На японский", "/translate На японский"])
async def test_translator_clarifies_using_original_turn(harness, followup):
    send, repo, client, _ = harness
    await send("/translate")
    client.complete.assert_not_awaited()
    question = "На какой язык перевести?"
    client.complete.side_effect = [
        translation_answer(question, None),
        translation_answer("こんにちは", "японский"),
    ]
    text = "Переведи «Добрый день»."
    assert await send(text) == [question]
    assert repo.users[41].translation_language is None
    assert await send(followup) == ["こんにちは"]
    assert client.complete.call_args.args[0] == [
        {"role": "system", "content": PROMPTS["translate"]},
        {"role": "user", "content": text},
        {"role": "assistant", "content": question},
        {"role": "user", "content": "На японский"},
    ]
    assert repo.users[41].translation_language == "японский"


async def test_inline_request_and_new_language_are_decided_by_model(harness):
    send, repo, client, _ = harness
    text = "Скажи спасибо, как в Италии"
    client.complete.side_effect = [
        translation_answer("Grazie!", "итальянский"),
        translation_answer("Danke!", "немецкий"),
        translation_answer("Merci!", "французский"),
    ]
    assert (await send("/translate " + text))[-1] == "Grazie!"
    assert client.complete.call_args.args[0][-1]["content"] == text
    assert repo.users[41].translation_language == "итальянский"
    other = "На английский: спасибо. Хотя нет, лучше как в Берлине."
    assert await send(other) == ["Danke!"]
    messages = client.complete.call_args.args[0]
    assert messages[0] == {"role": "system", "content": PROMPTS["translate"]}
    assert messages[-1] == {"role": "user", "content": other}
    assert any("итальянский" in m["content"] for m in messages if m["role"] == "user")
    assert repo.users[41].translation_language == "немецкий"
    assert repo.users[41].turns == [Turn(other, "Danke!")]
    assert (await send("/translate А в Париже?", 42))[-1] == "Merci!"
    assert len(client.complete.call_args.args[0]) == 2
    assert repo.users[42].translation_language == "французский"
    assert repo.users[41].translation_language == "немецкий"


async def test_language_only_and_reset_clear_preference(harness):
    send, repo, client, _ = harness
    client.complete.side_effect = [
        translation_answer("Что перевести?", "турецкий"),
        translation_answer("İyi akşamlar.", "турецкий"),
    ]
    assert (await send("/translate По-турецки, пожалуйста"))[-1] == "Что перевести?"
    assert repo.users[41].translation_language == "турецкий"
    await send("/reset")
    assert await send("Добрый вечер") == ["İyi akşamlar."]
    assert len(client.complete.call_args.args[0]) == 2
    assert client.complete.call_args.args[0][-1]["content"] == "Добрый вечер"


@pytest.mark.parametrize("kind", ["timeout", "quota", "invalid", "unavailable", "truncated"])
async def test_failed_language_change_keeps_history(harness, kind):
    send, repo, client, _ = harness
    client.complete.return_value = translation_answer("Hi")
    await send("/translate Переведи привет на английский")
    before = repo.users[41].turns[:]
    if kind in {"invalid", "truncated"}:
        client.complete.return_value = Completion(
            '{"language":"датский","reply":', {}, "length" if kind == "truncated" else "stop"
        )
    else:
        client.complete.side_effect = LLMError(kind)
    assert await send("А на датский?") == [ERRORS[kind]]
    assert repo.users[41].translation_language == "английский"
    assert repo.users[41].turns == before


@pytest.mark.parametrize(
    "invalid",
    [
        "not json",
        "[]",
        "null",
        "{}",
        '{"reply":"Hey"}',
        '{"reply":"Hey","language":null,"extra":42}',
        '{"language":"немецкий","language":null,"reply":"Hey"}',
        translation_answer("Hey", []).text,
        translation_answer("Hey", 1).text,
        translation_answer("Hey", "a").text,
        translation_answer("Hey", "a" * 41).text,
        translation_answer("Hey", " English ").text,
        translation_answer("Hey", "foo\nbar").text,
        translation_answer(None).text,
        translation_answer(["test"]).text,
        translation_answer("  \t").text,
        translation_answer("a\x00").text,
        r'{"language":null,"reply":"\ud800"}',
    ],
)
def test_reject_invalid_or_ambiguous_translation(invalid):
    with pytest.raises(LLMError, match="invalid"):
        decode_translation(Completion(invalid, {}, "stop"))


@pytest.mark.parametrize("language", ["аб", "а" * 40, None])
def test_reply_preserves_format_and_metadata(language):
    text = "  **Hi**\n\n  code()"
    data = Completion(translation_answer(text, language).text, {"total_tokens": 25}, "stop")
    assert decode_translation(data) == (Completion(text, data.usage, "stop"), language)
