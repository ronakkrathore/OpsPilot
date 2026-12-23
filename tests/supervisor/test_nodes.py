from unittest.mock import AsyncMock

import pytest

from opspilot.supervisor.nodes import build_routing_node
from opspilot.supervisor.graph import build_supervisor_graph


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "response, expected",
    [
        ("analyst", "analyst"),
        ("rag", "rag"),
        ("both", "both"),
        ("clarification", "clarification"),
    ],
)
async def test_routing_node_classifies_routes(response, expected):
    llm = AsyncMock()
    llm.generate.return_value = response

    node = build_routing_node(llm)

    result = await node({
        "question": "Test business question",
    })

    assert result["route"] == expected
    llm.generate.assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "response",
    [
        "unknown",
        "I think analyst",
        "",
        "ANALYST ROUTE",
    ],
)
async def test_routing_node_defaults_invalid_response_to_clarification(response):
    llm = AsyncMock()
    llm.generate.return_value = response

    node = build_routing_node(llm)

    result = await node({
        "question": "Test question",
    })

    assert result["route"] == "clarification"



@pytest.mark.asyncio
@pytest.mark.parametrize(
    "route, expected_text",
    [
        ("analyst", "Analyst execution"),
        ("rag", "RAG execution"),
        ("both", "Combined synthesis"),
        ("clarification", "clarify"),
    ],
)
async def test_supervisor_graph_routes_correctly(route, expected_text):
    llm = AsyncMock()
    if route == "both":
        llm.generate.side_effect = [
            route,
            (
                '{"analyst_question":"Calculate business metrics.",'
                '"rag_question":"Retrieve relevant company policies."}'
            ),
            expected_text,
        ]
    else:
        llm.generate.return_value = route

    analyst = AsyncMock()
    analyst.run.return_value = {
        "final_answer": "Analyst execution test response",
        "error": "",
    }

    rag = AsyncMock()
    rag.run.return_value = {
        "final_answer": "RAG execution test response",
        "sources": [],
        "error": "",
    }

    graph = build_supervisor_graph(
        llm,
        analyst=analyst,
        rag=rag,
    )

    result = await graph.ainvoke({
        "question": "Test question",
    })

    assert result["route"] == route
    assert expected_text.lower() in result["final_answer"].lower()

    if route == "analyst":
        analyst.run.assert_awaited_once_with("Test question")
        rag.run.assert_not_awaited()

    elif route == "rag":
        rag.run.assert_awaited_once_with("Test question")
        analyst.run.assert_not_awaited()

    elif route == "both":
        analyst.run.assert_awaited_once_with("Calculate business metrics.")
        rag.run.assert_awaited_once_with("Retrieve relevant company policies.")

    else:
        analyst.run.assert_not_awaited()
        rag.run.assert_not_awaited()



@pytest.mark.asyncio
async def test_analyst_failure_is_captured():
    llm = AsyncMock()
    llm.generate.return_value = "analyst"

    analyst = AsyncMock()
    analyst.run.side_effect = RuntimeError("Database unavailable")

    rag = AsyncMock()

    graph = build_supervisor_graph(
        llm,
        analyst=analyst,
        rag=rag,
    )

    result = await graph.ainvoke({
        "question": "Calculate total sales",
    })

    assert "couldn't complete" in result["final_answer"].lower()
    assert "Analyst execution failed" in result["error"]
    rag.run.assert_not_awaited()


@pytest.mark.asyncio
async def test_rag_failure_is_captured():
    llm = AsyncMock()
    llm.generate.return_value = "rag"

    analyst = AsyncMock()

    rag = AsyncMock()
    rag.run.side_effect = RuntimeError("Vector database unavailable")

    graph = build_supervisor_graph(
        llm,
        analyst=analyst,
        rag=rag,
    )

    result = await graph.ainvoke({
        "question": "What is our procurement policy?",
    })

    assert "couldn't retrieve" in result["final_answer"].lower()
    assert "RAG execution failed" in result["error"]
    analyst.run.assert_not_awaited()

@pytest.mark.asyncio
async def test_routing_node_handles_llm_failure():
    llm = AsyncMock()
    llm.generate.side_effect = RuntimeError("Groq unavailable")

    node = build_routing_node(llm)

    result = await node({
        "question": "Calculate total sales",
    })

    assert result["route"] == "clarification"
    assert "Supervisor routing failed" in result["error"]

@pytest.mark.asyncio
async def test_supervisor_graph_handles_routing_failure():
    llm = AsyncMock()
    llm.generate.side_effect = RuntimeError("Groq unavailable")

    analyst = AsyncMock()
    rag = AsyncMock()

    graph = build_supervisor_graph(
        llm,
        analyst=analyst,
        rag=rag,
    )

    result = await graph.ainvoke({
        "question": "Calculate total sales",
    })

    assert result["route"] == "clarification"
    assert "temporarily unavailable" in result["final_answer"].lower()
    assert "Supervisor routing failed" in result["error"]

    analyst.run.assert_not_awaited()
    rag.run.assert_not_awaited()

@pytest.mark.asyncio
async def test_routing_failure_returns_service_unavailable_message():
    llm = AsyncMock()
    llm.generate.side_effect = RuntimeError("Groq unavailable")

    analyst = AsyncMock()
    rag = AsyncMock()

    graph = build_supervisor_graph(
        llm,
        analyst=analyst,
        rag=rag,
    )

    result = await graph.ainvoke({
        "question": "Calculate total sales",
    })

    assert "temporarily unavailable" in result["final_answer"].lower()
    assert "Supervisor routing failed" in result["error"]

    analyst.run.assert_not_awaited()
    rag.run.assert_not_awaited()