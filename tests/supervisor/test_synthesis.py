from unittest.mock import AsyncMock

import pytest

from opspilot.supervisor.combined import (
    build_synthesis_prompt,
    synthesize_combined_answer,
)


@pytest.mark.asyncio
async def test_successful_synthesis():
    analyst_result = {
        "final_answer": "Supplier A had the highest spending.",
    }

    rag_result = {
        "final_answer": "High-risk suppliers require reviews every six months.",
        "sources": [],
    }

    llm = AsyncMock()
    llm.generate.return_value = "Supplier A had the highest spending. High-risk suppliers require six-month reviews."

    answer = await synthesize_combined_answer(
        question="Analyze supplier spending and review compliance.",
        analyst_result=analyst_result,
        rag_result=rag_result,
        errors=[],
        llm=llm,
    )

    assert "Supplier A" in answer
    llm.generate.assert_awaited_once()


@pytest.mark.asyncio
async def test_partial_synthesis_does_not_call_llm():
    analyst_result = {
        "final_answer": "Supplier A had the highest spending.",
    }

    rag_result = {}

    llm = AsyncMock()

    answer = await synthesize_combined_answer(
        question="Analyze supplier spending and review compliance.",
        analyst_result=analyst_result,
        rag_result=rag_result,
        errors=["RAG execution failed: database unavailable"],
        llm=llm,
    )

    assert "Supplier A" in answer
    assert "partial answer" in answer
    assert "RAG execution failed" in answer
    llm.generate.assert_not_awaited()


@pytest.mark.asyncio
async def test_both_agents_failing_returns_controlled_response():
    llm = AsyncMock()

    answer = await synthesize_combined_answer(
        question="Test question",
        analyst_result={},
        rag_result={},
        errors=[
            "Analyst execution failed",
            "RAG execution failed",
        ],
        llm=llm,
    )

    assert "both specialist agents failed" in answer
    llm.generate.assert_not_awaited()


def test_synthesis_prompt_includes_both_results():
    prompt = build_synthesis_prompt(
        question="Check supplier spending and compliance.",
        analyst_result={
            "final_answer": "Supplier A spent ₹10 lakh.",
        },
        rag_result={
            "final_answer": "High-risk suppliers require six-month reviews.",
            "sources": [],
        },
    )

    assert "₹10 lakh" in prompt
    assert "six-month reviews" in prompt
    assert "Check supplier spending and compliance." in prompt
    assert "Do not invent figures" in prompt


from unittest.mock import AsyncMock

import pytest

from opspilot.supervisor.combined import preserve_rag_citations


def test_preserve_rag_citations_adds_missing_citations():
    rag_answer = (
        "Finance approval is required "
        "[FIN-GOV-001, page 3]."
    )

    synthesized = "Finance approval is required."

    result = preserve_rag_citations(synthesized, rag_answer)

    assert "[FIN-GOV-001, page 3]" in result


def test_preserve_rag_citations_does_not_duplicate_citations():
    rag_answer = "Approval is required [FIN-GOV-001, page 3]."
    synthesized = "Approval is required [FIN-GOV-001, page 3]."

    result = preserve_rag_citations(synthesized, rag_answer)

    assert result.count("[FIN-GOV-001, page 3]") == 1


def test_preserve_rag_citations_handles_multiple_citations():
    rag_answer = (
        "Approval is required "
        "[FIN-GOV-001, page 3] "
        "[PROC-POL-001, page 5]."
    )

    result = preserve_rag_citations(
        "Approval is required.",
        rag_answer,
    )

    assert "[FIN-GOV-001, page 3]" in result
    assert "[PROC-POL-001, page 5]" in result


def test_preserve_rag_citations_handles_no_citations():
    result = preserve_rag_citations(
        "Business analysis complete.",
        "No supporting documents found.",
    )

    assert result == "Business analysis complete."