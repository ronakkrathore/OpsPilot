
from unittest.mock import AsyncMock

import pytest

from opspilot.rag.generator import (
    RAGGenerator,
    SourceReference,
    build_rag_prompt,
)
from opspilot.rag.retriever import RetrievedChunk


@pytest.fixture
def sample_chunk():
    return RetrievedChunk(
        chunk_id="FIN-GOV-001-P003-C0007",
        document_id="FIN-GOV-001",
        filename="FIN-GOV-001.pdf",
        department="finance",
        page_start=3,
        page_end=3,
        section_heading="Approval Authority",
        text=(
            "Expenses exceeding ₹10,00,000 require "
            "CEO and Board approval."
        ),
        similarity=0.92,
    )


@pytest.fixture
def mock_provider():
    provider = AsyncMock()
    provider.generate.return_value = (
        "Expenses exceeding ₹10,00,000 require "
        "CEO and Board approval. "
        "[FIN-GOV-001, page 3]"
    )
    return provider


def test_build_rag_prompt_includes_question_and_context(sample_chunk):
    prompt = build_rag_prompt(
        question="What approval is required for expenses above ₹10,00,000?",
        chunks=[sample_chunk],
    )

    assert "What approval is required" in prompt
    assert "CEO and Board approval" in prompt
    assert "FIN-GOV-001" in prompt
    assert "FIN-GOV-001-P003-C0007" in prompt
    assert "Pages: 3-3" in prompt


def test_build_rag_prompt_includes_grounding_instructions(sample_chunk):
    prompt = build_rag_prompt(
        question="What approval is required?",
        chunks=[sample_chunk],
    )

    assert "ONLY the supplied documentation" in prompt
    assert "Do not invent policies" in prompt
    assert "documentation is insufficient" in prompt
    assert "Never fabricate" in prompt


def test_build_rag_prompt_rejects_empty_question(sample_chunk):
    with pytest.raises(ValueError, match="Question cannot be empty"):
        build_rag_prompt("", [sample_chunk])


def test_build_rag_prompt_rejects_empty_chunks():
    with pytest.raises(ValueError, match="At least one retrieved chunk"):
        build_rag_prompt("Test question", [])


@pytest.mark.asyncio
async def test_generator_returns_answer_and_sources(
    sample_chunk,
    mock_provider,
):
    generator = RAGGenerator(provider=mock_provider)

    result = await generator.generate(
        question="What approval is required?",
        chunks=[sample_chunk],
    )

    assert result.answer.startswith("Expenses exceeding")
    assert len(result.sources) == 1

    assert result.sources[0] == SourceReference(
        chunk_id="FIN-GOV-001-P003-C0007",
        document_id="FIN-GOV-001",
        filename="FIN-GOV-001.pdf",
        page_start=3,
        page_end=3,
    )

    mock_provider.generate.assert_awaited_once()


@pytest.mark.asyncio
async def test_generator_returns_insufficient_context_without_llm_call(
    mock_provider,
):
    generator = RAGGenerator(provider=mock_provider)

    result = await generator.generate(
        question="What is the company's leave policy?",
        chunks=[],
    )

    assert "could not find relevant documentation" in result.answer
    assert result.sources == ()
    mock_provider.generate.assert_not_awaited()


@pytest.mark.asyncio
async def test_generator_rejects_empty_question(
    sample_chunk,
    mock_provider,
):
    generator = RAGGenerator(provider=mock_provider)

    with pytest.raises(ValueError, match="Question cannot be empty"):
        await generator.generate("", [sample_chunk])

    mock_provider.generate.assert_not_awaited()


@pytest.mark.asyncio
async def test_generator_propagates_provider_errors(
    sample_chunk,
    mock_provider,
):
    mock_provider.generate.side_effect = RuntimeError("Groq API error")

    generator = RAGGenerator(provider=mock_provider)

    with pytest.raises(RuntimeError, match="Groq API error"):
        await generator.generate(
            question="What approval is required?",
            chunks=[sample_chunk],
        )
