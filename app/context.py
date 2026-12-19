import json
from dataclasses import dataclass


class InputTooLong(ValueError):
    pass


@dataclass(frozen=True)
class Turn:
    user: str
    assistant: str


def estimate_tokens(text: str) -> int:
    # Conservative byte estimate, independent of the provider's tokenizer.
    return len(text.encode("utf-8")) + 16


def field_cost(fields: dict) -> int:
    if not fields:
        return 0
    return len(json.dumps(fields, ensure_ascii=False, separators=(",", ":")).encode())


def message_cost(messages: list[dict]) -> int:
    return sum(
        estimate_tokens(m.get("content") or "")
        + field_cost({k: v for k, v in m.items() if k not in {"role", "content"}})
        for m in messages
    )


def _excerpt(text: str, size: int) -> str:
    raw = text.encode("utf-8")
    if len(raw) <= size:
        return text
    marker = "\n[…фрагмент пропущен…]\n"
    room = size - len(marker.encode())
    head = room // 3
    return (
        raw[:head].decode(errors="ignore") + marker + raw[-(room - head) :].decode(errors="ignore")
    )


def build_context(
    prompt: str, history: list[Turn], text: str, max_messages: int, max_tokens: int
) -> list[dict[str, str]]:
    budget = max_tokens - estimate_tokens(prompt) - estimate_tokens(text)
    if budget < 0:
        raise InputTooLong
    selected = []
    for turn in reversed(history):
        cost = estimate_tokens(turn.user) + estimate_tokens(turn.assistant)
        if len(selected) * 2 + 2 > max_messages:
            break
        if cost > budget:
            # Keep both roles and the end of the last answer for follow-up questions.
            room = budget - 2 * estimate_tokens("")
            if not selected and room >= 256:
                user_size = min(
                    len(turn.user.encode()), max(room // 2, room - len(turn.assistant.encode()))
                )
                selected.append(
                    Turn(_excerpt(turn.user, user_size), _excerpt(turn.assistant, room - user_size))
                )
            break
        selected.append(turn)
        budget -= cost
    messages = [{"role": "system", "content": prompt}]
    for turn in reversed(selected):
        messages.extend(
            [
                {"role": "user", "content": turn.user},
                {"role": "assistant", "content": turn.assistant},
            ]
        )
    messages.append({"role": "user", "content": text})
    return messages
