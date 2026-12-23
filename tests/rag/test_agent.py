from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from opspilot.rag.agent import RAGAgent
from opspilot.rag.generator import GeneratedAnswer


@pytest.fixture
def agent():
    with (
        patch("opspilot.rag.agent.EmbeddingModel"),
        patch("opspilot.rag.agent.RAGGenerator"),
    ):
        return RAGAgent()


@pytest.mark.asyncio
async def test_run_returns_generated_answer(agent):
    chunks = [MagicMock()]
    generated = GeneratedAnswer(
        answer="Supplier reviews are required annually.",
        sources=(),
    )

    agent.generator.generate = AsyncMock(return_value=generated)

    with patch(
        "opspilot.rag.agent.retrieve_reranked_chunks",
        return_value=chunks,
    ) as retrieve:
        result = await agent.run("What is the supplier review frequency?")

    retrieve.assert_called_once()
    agent.generator.generate.assert_awaited_once_with(
        question="What is the supplier review frequency?",
        chunks=chunks,
    )

    assert result["final_answer"] == generated.answer
    assert result["sources"] == generated.sources
    assert result["error"] == ""


@pytest.mark.asyncio
@pytest.mark.parametrize("question", ["", "   ", None])
async def test_run_rejects_invalid_question(agent, question):
    with pytest.raises(ValueError, match="Question cannot be empty"):
        await agent.run(question)