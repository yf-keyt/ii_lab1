"""Regression cases for the lab1-v2 audit."""

import pytest
from test_lab1 import TOKEN, translation_answer
from test_lab1 import harness as router_harness

from app.config import ConfigError, Settings
from app.context import Turn, build_context, estimate_tokens
from app.prompts import PROMPTS

harness = router_harness


async def test_repeated_mode_preserves_input(harness):
    send, repo, client, _ = harness
    await send("Кодовое слово")
    await send("/study")
    assert len(repo.users[41].turns) == 1
    await send("/review print(1)")
    assert repo.users[41].turns == []
    client.complete.assert_awaited_once()


async def test_reset_forgets_language(harness):
    send, repo, client, _ = harness
    client.complete.return_value = translation_answer("Hi")
    await send("/translate привет по-английски")
    await send("/reset")
    assert repo.users[41].translation_language is None


def test_full_message_and_large_recent_pair():
    settings = Settings(bot_token=TOKEN, postgres_password="fake")
    for p in PROMPTS.values():
        text = "😀" * 4096
        ctx = build_context(
            p, [Turn("вопрос", "я" * 60000 + "хвост")], text, 20, settings.history_max_tokens
        )
        assert [x["role"] for x in ctx] == ["system", "user", "assistant", "user"]
        assert ctx[-2]["content"].endswith("хвост")
        assert ctx[-1]["content"] == text
        assert sum(estimate_tokens(x["content"]) for x in ctx) <= settings.history_max_tokens


@pytest.mark.parametrize(
    ("key", "value"),
    [("HISTORY_MAX_TOKENS", "2048"), ("HISTORY_MAX_MESSAGES", "1"), ("HISTORY_MAX_MESSAGES", "3")],
)
def test_unusable_limits_rejected(tmp_path, key, value):
    with pytest.raises(ConfigError, match=key):
        Settings.load(
            tmp_path / "absent",
            environ={
                "BOT_TOKEN": TOKEN,
                "POSTGRES_PASSWORD": "fake",
                "LLM_API_KEY": "fake",
                key: value,
            },
        )


async def test_inline_translation_confirms_mode_and_accepts_absolute_path(harness):
    send, repo, client, _ = harness
    await send("/usr/bin/python --version")
    assert client.complete.call_args.args[0][-1]["content"] == "/usr/bin/python --version"
    client.complete.return_value = translation_answer("Hi")
    assert await send("/translate привет по-английски") == [
        "Режим: /translate. История очищена.",
        "Hi",
    ]
    assert repo.users[41].turns == [Turn("привет по-английски", "Hi")]


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("MINUTE_LIMIT", "21"),
        ("USER_MINUTE_LIMIT", "0"),
        ("USER_DAILY_LIMIT", "51"),
        ("DAILY_LIMIT", "-1"),
    ],
)
def test_bad_quota_config(tmp_path, key, value):
    with pytest.raises(ConfigError, match=key):
        Settings.load(
            tmp_path / "absent",
            environ={
                "BOT_TOKEN": TOKEN,
                "POSTGRES_PASSWORD": "fake",
                "LLM_API_KEY": "fake",
                key: value,
            },
        )


@pytest.mark.parametrize("status", ["ok", "degraded"])
def test_cli_exposes_only_operational_metrics(status, capsys, monkeypatch):
    import io
    import json
    from unittest.mock import Mock
    from urllib.error import HTTPError

    from app import healthcheck

    check = Mock()
    raw = json.dumps(
        {"status": status, "pending": 3, "local_daily_remaining": 12, "secret": "hidden"}
    )
    if status == "ok":
        check.open.return_value = io.StringIO(raw)
    else:
        check.open.side_effect = HTTPError(
            "http://localhost", 503, "failure", {}, io.BytesIO(raw.encode())
        )
    monkeypatch.setattr(healthcheck, "build_opener", Mock(return_value=check))
    monkeypatch.setattr(healthcheck.Settings, "load", Mock(return_value=Mock(health_port=8888)))
    monkeypatch.setattr("sys.argv", ["check"])
    assert healthcheck.main() == int(status != "ok")
    output = capsys.readouterr().out
    assert status in output and "pending" in output and "12" in output
    assert "secret" not in output and "hidden" not in output
