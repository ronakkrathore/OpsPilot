from types import SimpleNamespace

import pytest

from opspilot.llm.groq_provider import GroqProvider
from opspilot.config import Settings


@pytest.fixture
def settings(monkeypatch):
    configured = Settings(
        groq_api_key="test-api-key",
        groq_model="test-model",
    )

    monkeypatch.setattr(
        "opspilot.llm.groq_provider.get_settings",
        lambda: configured,
    )


def test_provider_initialization(settings):
    provider = GroqProvider()

    assert provider.model == "test-model"
    assert provider.client is not None


def test_provider_rejects_missing_api_key(monkeypatch):
    monkeypatch.setattr(
        "opspilot.llm.groq_provider.get_settings",
        lambda: Settings(
            groq_api_key=None,
            groq_model="test-model",
        ),
    )

    with pytest.raises(ValueError, match="GROQ_API_KEY"):
        GroqProvider()


def test_provider_rejects_missing_model(monkeypatch):
    monkeypatch.setattr(
        "opspilot.llm.groq_provider.get_settings",
        lambda: Settings(
            groq_api_key="test-api-key",
            groq_model=None,
        ),
    )

    with pytest.raises(ValueError, match="GROQ_MODEL"):
        GroqProvider()


@pytest.mark.asyncio
async def test_generate_returns_response(settings, monkeypatch):
    class FakeCompletions:
        async def create(self, **kwargs):
            assert kwargs["model"] == "test-model"
            assert kwargs["temperature"] == 0

            return SimpleNamespace(
                choices=[
                    SimpleNamespace(
                        message=SimpleNamespace(
                            content="SELECT 1"
                        )
                    )
                ]
            )

    class FakeAsyncGroq:
        def __init__(self, **kwargs):
            self.chat = SimpleNamespace(
                completions=FakeCompletions()
            )

    monkeypatch.setattr(
        "opspilot.llm.groq_provider.AsyncGroq",
        FakeAsyncGroq,
    )

    provider = GroqProvider()

    result = await provider.generate("Generate SQL")

    assert result == "SELECT 1"


@pytest.mark.asyncio
async def test_generate_rejects_empty_prompt(settings):
    provider = GroqProvider()

    with pytest.raises(ValueError, match="Prompt cannot be empty"):
        await provider.generate("   ")