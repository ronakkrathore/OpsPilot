
from unittest.mock import AsyncMock

import pytest
from fastapi.testclient import TestClient

from opspilot.api.main import create_app


@pytest.fixture
def mock_supervisor():
    supervisor = AsyncMock()
    supervisor.run.return_value = {
        "route": "analyst",
        "final_answer": "Total sales were 150000.",
        "analyst_result": {"final_answer": "Total sales were 150000."},
        "rag_result": {},
        "sources": [],
        "error": "",
    }
    return supervisor


@pytest.fixture
def client(mock_supervisor):
    app = create_app(supervisor_factory=lambda: mock_supervisor)

    with TestClient(app) as test_client:
        yield test_client


def test_health_endpoint(client):
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_query_endpoint_returns_successful_response(client, mock_supervisor):
    response = client.post(
        "/api/v1/query",
        json={"question": "What were our total sales?"},
    )

    assert response.status_code == 200

    data = response.json()
    assert data["question"] == "What were our total sales?"
    assert data["route"] == "analyst"
    assert data["status"] == "success"
    assert data["final_answer"] == "Total sales were 150000."
    assert data["sources"] == []
    assert data["error"] is None

    mock_supervisor.run.assert_awaited_once_with(
        "What were our total sales?"
    )


def test_query_endpoint_rejects_empty_question(client, mock_supervisor):
    response = client.post(
        "/api/v1/query",
        json={"question": "   "},
    )

    assert response.status_code == 422
    mock_supervisor.run.assert_not_awaited()


def test_query_endpoint_rejects_missing_question(client, mock_supervisor):
    response = client.post("/api/v1/query", json={})

    assert response.status_code == 422
    mock_supervisor.run.assert_not_awaited()



def test_query_endpoint_handles_unexpected_exception(mock_supervisor):
    mock_supervisor.run.side_effect = RuntimeError("Internal database details")

    app = create_app(supervisor_factory=lambda: mock_supervisor)

    with TestClient(app, raise_server_exceptions=False) as test_client:
        response = test_client.post(
            "/api/v1/query",
            json={"question": "Show total sales"},
        )

    assert response.status_code == 500
    assert response.json()["detail"] == (
        "An internal error occurred while processing the query."
    )
    assert "Internal database details" not in response.text

