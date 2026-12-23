from groq import AsyncGroq

from opspilot.config import get_settings


class GroqProvider:
    """Generate responses using the Groq API."""

    def __init__(self):
        settings = get_settings()

        if not settings.groq_api_key:
            raise ValueError("GROQ_API_KEY is not configured")

        if not settings.groq_model:
            raise ValueError("GROQ_MODEL is not configured")

        self.client = AsyncGroq(
            api_key=settings.groq_api_key,
        )
        self.model = settings.groq_model

    async def generate(self, prompt: str) -> str:
        """Generate a response from the configured Groq model."""

        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("Prompt cannot be empty")

        response = await self.client.chat.completions.create(
            model=self.model,
            messages=[
                {
                    "role": "user",
                    "content": prompt,
                }
            ],
            temperature=0,
        )

        content = response.choices[0].message.content

        if not content or not content.strip():
            raise ValueError("Groq returned an empty response")

        return content.strip()