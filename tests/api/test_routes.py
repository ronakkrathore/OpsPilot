
from unittest.mock import AsyncMock

import pytest
from fastapi.testclient import TestClient

from opspilot.api.main import create_app


from datetime import datetime, timezone
from types import SimpleNamespace
from uuid import UUID, uuid4


class InMemoryConversationRepository:
    def __init__(self):
        self.conversations = {}

    def create_conversation(self, title):
        now = datetime.now(timezone.utc)
        conversation = SimpleNamespace(
            id=uuid4(),
            title=title,
            created_at=now,
            updated_at=now,
            messages=[],
        )
        self.conversations[conversation.id] = conversation
        return conversation

    def get_conversation(self, conversation_id):
        return self.conversations.get(conversation_id)

    def list_conversations(self):
        return sorted(
            self.conversations.values(),
            key=lambda conversation: conversation.updated_at,
            reverse=True,
        )

    def add_message(
        self, conversation_id, role, content, metadata=None
    ):
        conversation = self.get_conversation(conversation_id)
        if conversation is None:
            raise ValueError("Conversation not found.")

        message = SimpleNamespace(
            id=uuid4(),
            conversation_id=conversation_id,
            role=role,
            content=content,
            created_at=datetime.now(timezone.utc),
            metadata_json=metadata,
        )
        conversation.messages.append(message)
        conversation.updated_at = message.created_at
        return message

    def delete_conversation(self, conversation_id):
        return self.conversations.pop(conversation_id, None) is not None

    def close(self):
        pass



@pytest.fixture
def mock_repository():
    return InMemoryConversationRepository()


@pytest.fixture
def client(mock_supervisor, mock_repository):
    app = create_app(
        supervisor_factory=lambda: mock_supervisor,
        repository_factory=lambda: mock_repository,
    )

    with TestClient(app) as test_client:
        yield test_client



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



def test_query_endpoint_handles_unexpected_exception(
    mock_supervisor,
    mock_repository,
):
    mock_supervisor.run.side_effect = RuntimeError("Internal database details")

    app = create_app(
        supervisor_factory=lambda: mock_supervisor,
        repository_factory=lambda: mock_repository,
    )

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

def test_query_endpoint_returns_rag_success_with_sources(
    client,
    mock_supervisor,
):
    mock_supervisor.run.return_value = {
        "route": "rag",
        "rag_result": {
            "final_answer": "Supplier onboarding requires due diligence.",
            "sources": [],
            "error": "",
        },
        "final_answer": "Supplier onboarding requires due diligence.",
        "sources": [
            {
                "chunk_id": "chunk-001",
                "document_id": "PROC-POL-001",
                "filename": "procurement_policy.pdf",
                "page_start": 2,
                "page_end": 3,
            }
        ],
        "error": "",
    }

    response = client.post(
        "/api/v1/query",
        json={
            "question": "What checks are required before supplier onboarding?"
        },
    )

    assert response.status_code == 200

    data = response.json()
    assert data["route"] == "rag"
    assert data["status"] == "success"
    assert data["final_answer"] == (
        "Supplier onboarding requires due diligence."
    )
    assert len(data["sources"]) == 1
    assert data["sources"][0] == {
        "chunk_id": "chunk-001",
        "document_id": "PROC-POL-001",
        "filename": "procurement_policy.pdf",
        "page_start": 2,
        "page_end": 3,
    }
    assert data["error"] is None


def test_query_endpoint_returns_combined_partial_response(
    client,
    mock_supervisor,
):
    mock_supervisor.run.return_value = {
        "route": "both",
        "analyst_result": {
            "final_answer": "",
            "error": "Analyst execution failed.",
        },
        "rag_result": {
            "final_answer": "Purchase orders require approval.",
            "sources": [],
            "error": "",
        },
        "final_answer": (
            "Purchase orders require approval. "
            "The business data analysis could not be completed."
        ),
        "sources": [
            {
                "chunk_id": "chunk-002",
                "document_id": "FIN-GOV-001",
                "filename": "financial_governance.pdf",
                "page_start": 4,
                "page_end": 4,
            }
        ],
        "error": "Analyst execution failed.",
    }

    response = client.post(
        "/api/v1/query",
        json={
            "question": (
                "How many purchases were made, and what approval "
                "controls apply?"
            )
        },
    )

    assert response.status_code == 200

    data = response.json()
    assert data["route"] == "both"
    assert data["status"] == "partial"
    assert "Purchase orders require approval." in data["final_answer"]
    assert "could not be completed" in data["final_answer"]
    assert len(data["sources"]) == 1
    assert data["sources"][0]["document_id"] == "FIN-GOV-001"
    assert data["sources"][0]["page_start"] == 4
    assert data["error"] == "Analyst execution failed."



def test_query_creates_conversation_and_persists_messages(
    client,
    mock_repository,
):
    response = client.post(
        "/api/v1/query",
        json={"question": "What were our total sales?"},
    )

    assert response.status_code == 200

    data = response.json()
    conversation_id = data["conversation_id"]

    assert conversation_id is not None

    conversation = mock_repository.get_conversation(
        UUID(conversation_id)
    )

    assert conversation is not None
    assert conversation.title == "What were our total sales?"
    assert len(conversation.messages) == 2

    assert conversation.messages[0].role == "user"
    assert conversation.messages[0].content == (
        "What were our total sales?"
    )

    assert conversation.messages[1].role == "assistant"
    assert conversation.messages[1].content == (
        "Total sales were 150000."
    )


def test_query_reuses_existing_conversation(
    client,
    mock_repository,
):
    first_response = client.post(
        "/api/v1/query",
        json={"question": "What were our total sales?"},
    )

    conversation_id = first_response.json()["conversation_id"]

    second_response = client.post(
        "/api/v1/query",
        json={
            "question": "Show the breakdown.",
            "conversation_id": conversation_id,
        },
    )

    assert second_response.status_code == 200
    assert second_response.json()["conversation_id"] == conversation_id

    conversation = mock_repository.get_conversation(
        UUID(conversation_id)
    )

    assert len(conversation.messages) == 4
    assert conversation.messages[2].role == "user"
    assert conversation.messages[3].role == "assistant"


def test_list_conversations(client):
    client.post(
        "/api/v1/query",
        json={"question": "What were our total sales?"},
    )

    response = client.get("/api/v1/conversations")

    assert response.status_code == 200
    assert len(response.json()) == 1
    assert response.json()[0]["title"] == (
        "What were our total sales?"
    )


def test_get_conversation_returns_messages_and_metadata(client):
    query_response = client.post(
        "/api/v1/query",
        json={"question": "What were our total sales?"},
    )

    conversation_id = query_response.json()["conversation_id"]

    response = client.get(
        f"/api/v1/conversations/{conversation_id}"
    )

    assert response.status_code == 200

    data = response.json()
    assert data["id"] == conversation_id
    assert len(data["messages"]) == 2

    assistant_message = data["messages"][1]

    assert assistant_message["role"] == "assistant"
    assert assistant_message["content"] == "Total sales were 150000."
    assert assistant_message["metadata"]["route"] == "analyst"
    assert assistant_message["metadata"]["status"] == "success"


def test_get_nonexistent_conversation_returns_404(client):
    response = client.get(
        f"/api/v1/conversations/{uuid4()}"
    )

    assert response.status_code == 404
    assert response.json()["detail"] == "Conversation not found."
