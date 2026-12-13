from app.config import Settings
from app.context import build_context
from app.llm import Completion, LLMClient
from app.model_output import validate_public_text
from app.prompts import PROMPTS
from app.storage import UserSession
from app.translation import translation_request


class Dialogue:
    def __init__(self, client: LLMClient, settings: Settings):
        self.client = client
        self.settings = settings

    async def respond(self, session: UserSession, text: str) -> Completion:
        preferences = await session.preferences()
        model_text = text
        if preferences.mode == "translate":
            language, content = translation_request(text, preferences.translation_language)
            await session.set_translation_language(language)
            model_text = f"Целевой язык: {language}\nТекст для перевода:\n{content}"
        messages = build_context(
            PROMPTS[preferences.mode],
            await session.history(),
            model_text,
            self.settings.history_max_messages,
            self.settings.history_max_tokens,
        )
        answer = await self.client.complete(messages, preferences.temperature)
        validate_public_text(answer.text, *PROMPTS.values())
        await session.save_turn(text, answer.text)
        return answer
