from unittest.mock import AsyncMock

import pytest

from opspilot.supervisor.combined import (
    decompose_combined_question,
)

from opspilot.supervisor.graph import build_supervisor_graph


@pytest.mark.asyncio
async def test_decomposes_combined_question():
    llm = AsyncMock()
    llm.generate.return_value = (
        '{"analyst_question":"Count current orders.",'
        '"rag_question":"Explain procurement controls."}'
    )

    result = await decompose_combined_question(
        question="How many orders exist and what procurement controls apply?",
        llm=llm,
    )

    assert result == {
        "analyst_question": "Count current orders.",
        "rag_question": "Explain procurement controls.",
    }

    llm.generate.assert_awaited_once()


@pytest.mark.asyncio
async def test_rejects_invalid_json():
    llm = AsyncMock()
    llm.generate.return_value = "not json"

    with pytest.raises(ValueError, match="invalid JSON"):
        await decompose_combined_question(
            "A combined question",
            llm,
        )


@pytest.mark.asyncio
async def test_rejects_missing_analyst_question():
    llm = AsyncMock()
    llm.generate.return_value = (
        '{"rag_question":"Explain procurement controls."}'
    )

    with pytest.raises(ValueError, match="Invalid Analyst question"):
        await decompose_combined_question(
            "A combined question",
            llm,
        )


@pytest.mark.asyncio
async def test_rejects_missing_rag_question():
    llm = AsyncMock()
    llm.generate.return_value = (
        '{"analyst_question":"Count orders."}'
    )

    with pytest.raises(ValueError, match="Invalid RAG question"):
        await decompose_combined_question(
            "A combined question",
            llm,
        )

@pytest.mark.asyncio
async def test_decomposition_failure_does_not_initialize_agents():
    llm = AsyncMock()
    llm.generate.side_effect = [
        "both",
        "invalid json",
    ]

    analyst = AsyncMock()
    rag = AsyncMock()

    graph = build_supervisor_graph(
        llm,
        analyst=analyst,
        rag=rag,
    )

    result = await graph.ainvoke({
        "question": "Compare sales with finance policy.",
    })

    assert result["route"] == "both"
    assert "couldn't safely separate" in result["final_answer"]
    assert "Question decomposition failed" in result["error"]

    analyst.run.assert_not_awaited()
    rag.run.assert_not_awaited()