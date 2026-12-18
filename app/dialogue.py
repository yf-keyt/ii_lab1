from app.config import Settings
from app.context import build_context, estimate_tokens
from app.llm import Completion, LLMClient, LLMError
from app.prompts import PROMPTS
from app.storage import UserSession
from app.translation import decode_translation


class Dialogue:
    def __init__(self, client: LLMClient, settings: Settings):
        self.client = client
        self.settings = settings

    async def generate(
        self, session: UserSession, text: str, before_call=None
    ) -> tuple[Completion, str | None]:
        preferences = await session.preferences()
        translating = preferences.mode == "translate"
        budget = self.settings.history_max_tokens
        preference = None
        if translating and preferences.translation_language:
            preference = f"Сохранённый язык перевода — {preferences.translation_language}."
            budget -= estimate_tokens(preference)
        messages = build_context(
            PROMPTS[preferences.mode],
            await session.history(),
            text,
            self.settings.history_max_messages,
            budget,
        )
        if preference:
            messages.insert(-1, {"role": "user", "content": preference})
        if before_call:
            await before_call()
        language = None
        if translating:
            result = await self.client.complete(messages, preferences.temperature, json_mode=True)
            if result.finish_reason == "length":
                raise LLMError("truncated")
            answer, language = decode_translation(result)
        else:
            answer = await self.client.complete(messages, preferences.temperature)
        return answer, language
