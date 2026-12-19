from app.config import Settings
from app.context import build_context, estimate_tokens
from app.llm import Completion, LLMClient
from app.model_output import validate_public_text
from app.prompts import PROMPTS
from app.storage import UserSession
from app.translation import decode_translation


class Dialogue:
    def __init__(self, client: LLMClient, settings: Settings):
        self.client = client
        self.settings = settings

    async def respond(self, session: UserSession, text: str) -> Completion:
        answer, language = await self.generate(session, text)
        await session.save_turn(text, answer.text, language=language)
        return answer

    async def generate(self, session: UserSession, text: str) -> tuple[Completion, str | None]:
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
        language = None
        if translating:
            result = await self.client.complete(messages, preferences.temperature, json_mode=True)
            answer, language = decode_translation(result)
        else:
            answer = await self.client.complete(messages, preferences.temperature)
        validate_public_text(answer.text, *PROMPTS.values())
        return answer, language
