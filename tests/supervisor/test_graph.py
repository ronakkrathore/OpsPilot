import asyncio
from unittest.mock import AsyncMock

import pytest

from opspilot.rag.generator import SourceReference
from opspilot.supervisor.graph import build_supervisor_graph


@pytest.mark.asyncio
async def test_both_agents_execute_concurrently_and_synthesize():
    analyst_started = asyncio.Event()
    rag_started = asyncio.Event()

    async def analyst_run(question):
        analyst_started.set()
        await asyncio.wait_for(rag_started.wait(), timeout=2)
        return {
            "final_answer": "Total sales were ₹50,000.",
            "error": "",
        }

    async def rag_run(question):
        rag_started.set()
        await asyncio.wait_for(analyst_started.wait(), timeout=2)
        return {
            "final_answer": "The policy requires Finance approval.",
            "sources": (SourceReference(
                chunk_id="chunk-1",
                document_id="FIN-GOV-001",
                filename="finance_policy.pdf",
                page_start=3,
                page_end=3,
            ),),
            "error": "",
        }

    llm = AsyncMock()
    llm.generate.side_effect = [
        "both",
        (
            '{"analyst_question":"Calculate total sales.",'
            '"rag_question":"Explain finance approval requirements."}'
        ),
        "Combined answer with business findings and policy requirements.",
    ]

    analyst = AsyncMock()
    analyst.run.side_effect = analyst_run

    rag = AsyncMock()
    rag.run.side_effect = rag_run

    graph = build_supervisor_graph(
        llm,
        analyst=analyst,
        rag=rag,
    )

    result = await graph.ainvoke({
        "question": "Compare sales with our finance approval policy.",
    })

    

    analyst.run.assert_awaited_once_with("Calculate total sales.")
    rag.run.assert_awaited_once_with(
        "Explain finance approval requirements."
    )

    assert result["route"] == "both"
    assert "Combined answer" in result["final_answer"]
    assert len(result["sources"]) == 1
    assert result["sources"][0].document_id == "FIN-GOV-001"
    assert result["error"] == ""

    assert llm.generate.await_count == 3


@pytest.mark.asyncio
async def test_both_route_preserves_rag_answer_when_analyst_fails():
    llm = AsyncMock()
    llm.generate.return_value = "both"

    llm = AsyncMock()
    llm.generate.side_effect = [
        "both",
        (
            '{"analyst_question":"Calculate total sales.",'
            '"rag_question":"Explain finance approval requirements."}'
        ),
    ]

    analyst = AsyncMock()
    analyst.run.side_effect = RuntimeError("Database unavailable")

    source = SourceReference(
        chunk_id="chunk-1",
        document_id="FIN-GOV-001",
        filename="finance_policy.pdf",
        page_start=3,
        page_end=3,
    )

    rag = AsyncMock()
    rag.run.return_value = {
        "final_answer": "Finance approval is required.",
        "sources": (source,),
        "error": "",
    }

    graph = build_supervisor_graph(llm, analyst=analyst, rag=rag)

    result = await graph.ainvoke({
        "question": "Compare sales with finance policy.",
    })

    assert "Finance approval is required" in result["final_answer"]
    assert "partial answer" in result["final_answer"].lower()
    assert "Analyst execution failed" in result["error"]
    assert result["sources"] == (source,)


@pytest.mark.asyncio
async def test_both_route_preserves_analyst_answer_when_rag_fails():
    llm = AsyncMock()
    llm.generate.return_value = "both"

    llm = AsyncMock()
    llm.generate.side_effect = [
        "both",
        (
            '{"analyst_question":"Calculate total sales.",'
            '"rag_question":"Explain finance approval requirements."}'
        ),
    ]

    analyst = AsyncMock()
    analyst.run.return_value = {
        "final_answer": "Total sales were ₹50,000.",
        "error": "",
    }

    rag = AsyncMock()
    rag.run.side_effect = RuntimeError("Vector database unavailable")

    graph = build_supervisor_graph(llm, analyst=analyst, rag=rag)

    result = await graph.ainvoke({
        "question": "Compare sales with finance policy.",
    })

    assert "Total sales were ₹50,000" in result["final_answer"]
    assert "partial answer" in result["final_answer"].lower()
    assert "RAG execution failed" in result["error"]
    assert result["sources"] == []


@pytest.mark.asyncio
async def test_both_route_reports_failure_when_both_agents_fail():
    llm = AsyncMock()
    llm.generate.return_value = "both"

    llm = AsyncMock()
    llm.generate.side_effect = [
        "both",
        (
            '{"analyst_question":"Calculate total sales.",'
            '"rag_question":"Explain finance approval requirements."}'
        ),
    ]

    analyst = AsyncMock()
    analyst.run.side_effect = RuntimeError("Database unavailable")

    rag = AsyncMock()
    rag.run.side_effect = RuntimeError("Vector database unavailable")

    graph = build_supervisor_graph(llm, analyst=analyst, rag=rag)

    result = await graph.ainvoke({
        "question": "Compare sales with finance policy.",
    })

    assert "both specialist agents failed" in result["final_answer"].lower()
    assert "Analyst execution failed" in result["error"]
    assert "RAG execution failed" in result["error"]
    assert result["sources"] == []