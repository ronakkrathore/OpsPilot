import pytest
from unittest.mock import AsyncMock, MagicMock

from opspilot.analyst.agent import AnalystAgent


@pytest.fixture
def agent(monkeypatch):
    db_client = MagicMock()
    db_client.connect = AsyncMock()
    db_client.disconnect = AsyncMock()

    graph = MagicMock()
    graph.ainvoke = AsyncMock(return_value={"final_answer": "There are 250 orders."})

    monkeypatch.setattr(
        "opspilot.analyst.agent.DBHubClient",
        lambda: db_client,
    )
    monkeypatch.setattr(
        "opspilot.analyst.agent.GroqProvider",
        MagicMock,
    )
    monkeypatch.setattr(
        "opspilot.analyst.agent.build_analyst_graph",
        lambda **kwargs: graph,
    )

    instance = AnalystAgent()
    return instance, db_client, graph


@pytest.mark.asyncio
async def test_agent_connects_invokes_graph_and_disconnects(agent):
    instance, db_client, graph = agent

    result = await instance.run("How many orders are there?")

    db_client.connect.assert_awaited_once()
    graph.ainvoke.assert_awaited_once_with({
        "question": "How many orders are there?",
    })
    db_client.disconnect.assert_awaited_once()

    assert result == {"final_answer": "There are 250 orders."}


@pytest.mark.asyncio
async def test_agent_disconnects_when_graph_execution_fails(agent):
    instance, db_client, graph = agent
    graph.ainvoke.side_effect = RuntimeError("Graph execution failed")

    with pytest.raises(RuntimeError, match="Graph execution failed"):
        await instance.run("How many orders are there?")

    db_client.connect.assert_awaited_once()
    db_client.disconnect.assert_awaited_once()