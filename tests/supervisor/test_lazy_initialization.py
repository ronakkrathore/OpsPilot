
from unittest.mock import AsyncMock, patch

import pytest

from opspilot.supervisor.graph import build_supervisor_graph


@pytest.mark.asyncio
async def test_analyst_route_does_not_initialize_rag():
    llm = AsyncMock()
    llm.generate.return_value = "analyst"

    analyst = AsyncMock()
    analyst.run.return_value = {
        "final_answer": "Analysis complete.",
        "error": "",
    }

    with (
        patch(
            "opspilot.supervisor.graph.AnalystAgent",
            return_value=analyst,
        ) as analyst_factory,
        patch(
            "opspilot.supervisor.graph.RAGAgent",
        ) as rag_factory,
    ):
        graph = build_supervisor_graph(llm)
        await graph.ainvoke({"question": "Show revenue."})

    analyst_factory.assert_called_once()
    rag_factory.assert_not_called()


@pytest.mark.asyncio
async def test_rag_route_does_not_initialize_analyst():
    llm = AsyncMock()
    llm.generate.return_value = "rag"

    rag = AsyncMock()
    rag.run.return_value = {
        "final_answer": "Policy found.",
        "sources": [],
        "error": "",
    }

    with (
        patch(
            "opspilot.supervisor.graph.AnalystAgent",
        ) as analyst_factory,
        patch(
            "opspilot.supervisor.graph.RAGAgent",
            return_value=rag,
        ) as rag_factory,
    ):
        graph = build_supervisor_graph(llm)
        await graph.ainvoke({"question": "Explain the expense policy."})

    rag_factory.assert_called_once()
    analyst_factory.assert_not_called()


@pytest.mark.asyncio
async def test_clarification_does_not_initialize_specialists():
    llm = AsyncMock()
    llm.generate.return_value = "clarification"

    with (
        patch("opspilot.supervisor.graph.AnalystAgent") as analyst_factory,
        patch("opspilot.supervisor.graph.RAGAgent") as rag_factory,
    ):
        graph = build_supervisor_graph(llm)
        await graph.ainvoke({"question": "Tell me something."})

    analyst_factory.assert_not_called()
    rag_factory.assert_not_called()
