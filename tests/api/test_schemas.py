import pytest
from pydantic import ValidationError

from opspilot.api.schemas import QueryRequest, QueryResponse


def test_query_request_accepts_valid_question():
    request = QueryRequest(question="Show monthly revenue.")
    assert request.question == "Show monthly revenue."


@pytest.mark.parametrize("question", ["", "   "])
def test_query_request_rejects_empty_question(question):
    with pytest.raises(ValidationError):
        QueryRequest(question=question)


def test_query_request_rejects_question_over_limit():
    with pytest.raises(ValidationError):
        QueryRequest(question="a" * 5001)


def test_query_response_accepts_valid_response():
    response = QueryResponse(
        question="Show revenue.",
        route="analyst",
        status="success",
        final_answer="Revenue increased.",
    )
    assert response.sources == []
    assert response.error is None


def test_query_response_rejects_invalid_route():
    with pytest.raises(ValidationError):
        QueryResponse(
            question="Test",
            route="unknown",
            status="success",
            final_answer="Answer",
        )