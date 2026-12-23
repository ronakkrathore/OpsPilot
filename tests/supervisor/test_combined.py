from unittest.mock import AsyncMock

import pytest

from opspilot.supervisor.combined import run_combined_agents


@pytest.mark.asyncio
async def test_both_agents_succeed():
    analyst = AsyncMock()
    analyst.run.return_value = {
        "final_answer": "Supplier A had the highest spending.",
        "error": "",
    }

    rag = AsyncMock()
    rag.run.return_value = {
        "final_answer": "High-risk suppliers require reviews every six months.",
        "sources": ["source-1"],
        "error": "",
    }

    result = await run_combined_agents(
        analyst_question="Analyze supplier spending.",
        rag_question="Explain supplier review requirements.",
        analyst=analyst,
        rag=rag,
    )

    analyst.run.assert_awaited_once_with(
        "Analyze supplier spending."
    )
    rag.run.assert_awaited_once_with(
        "Explain supplier review requirements."
    )

    assert result["analyst_success"] is True
    assert result["rag_success"] is True
    assert result["errors"] == []
    assert result["analyst_result"]["final_answer"] == (
        "Supplier A had the highest spending."
    )
    assert result["rag_result"]["sources"] == ["source-1"]


@pytest.mark.asyncio
async def test_analyst_failure_preserves_rag_result():
    analyst = AsyncMock()
    analyst.run.side_effect = RuntimeError("Database unavailable")

    rag = AsyncMock()
    rag.run.return_value = {
        "final_answer": "High-risk suppliers require six-month reviews.",
        "sources": ["source-1"],
        "error": "",
    }

    result = await run_combined_agents(
        analyst_question="Analyze supplier spending.",
        rag_question="Explain supplier review requirements.",
        analyst=analyst,
        rag=rag,
    )

    assert result["analyst_success"] is False
    assert result["rag_success"] is True
    assert len(result["errors"]) == 1
    assert result["rag_result"]["sources"] == ["source-1"]


@pytest.mark.asyncio
async def test_rag_failure_preserves_analyst_result():
    analyst = AsyncMock()
    analyst.run.return_value = {
        "final_answer": "Supplier A had the highest spending.",
        "error": "",
    }

    rag = AsyncMock()
    rag.run.side_effect = RuntimeError("Vector database unavailable")

    result = await run_combined_agents(
        analyst_question="Analyze supplier spending.",
        rag_question="Explain supplier review requirements.",
        analyst=analyst,
        rag=rag,
    )

    assert result["analyst_success"] is True
    assert result["rag_success"] is False
    assert len(result["errors"]) == 1
    assert result["analyst_result"]["final_answer"] == (
        "Supplier A had the highest spending."
    )


@pytest.mark.asyncio
async def test_both_agents_fail():
    analyst = AsyncMock()
    analyst.run.side_effect = RuntimeError("Database unavailable")

    rag = AsyncMock()
    rag.run.side_effect = RuntimeError("Vector database unavailable")

    result = await run_combined_agents(
        analyst_question="Analyze supplier spending.",
        rag_question="Explain supplier review requirements.",
        analyst=analyst,
        rag=rag,
    )

    assert result["analyst_success"] is False
    assert result["rag_success"] is False
    assert len(result["errors"]) == 2