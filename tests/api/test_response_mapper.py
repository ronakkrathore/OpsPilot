
import pytest

from opspilot.api.response_mapper import map_supervisor_response


def test_analyst_success():
    result = {
        "route": "analyst",
        "analyst_result": {
            "final_answer": "Revenue increased by 15%.",
            "error": "",
        },
        "final_answer": "Revenue increased by 15%.",
        "sources": [],
        "error": "",
    }

    response = map_supervisor_response("Show revenue.", result)

    assert response.status == "success"
    assert response.route == "analyst"
    assert response.error is None


def test_analyst_failure():
    result = {
        "route": "analyst",
        "analyst_result": {
            "final_answer": "Analysis failed.",
            "error": "Database unavailable",
        },
        "final_answer": "Analysis failed.",
        "sources": [],
        "error": "Database unavailable",
    }

    response = map_supervisor_response("Show revenue.", result)

    assert response.status == "error"
    assert response.error == "Database unavailable"


def test_rag_success():
    result = {
        "route": "rag",
        "rag_result": {
            "final_answer": "The expense limit is ₹30,000.",
            "sources": [],
            "error": "",
        },
        "final_answer": "The expense limit is ₹30,000.",
        "sources": [],
        "error": "",
    }

    response = map_supervisor_response("Explain expenses.", result)

    assert response.status == "success"
    assert response.route == "rag"


def test_rag_failure():
    result = {
        "route": "rag",
        "rag_result": {
            "final_answer": "Retrieval failed.",
            "sources": [],
            "error": "Vector database unavailable",
        },
        "final_answer": "Retrieval failed.",
        "sources": [],
        "error": "Vector database unavailable",
    }

    response = map_supervisor_response("Explain expenses.", result)

    assert response.status == "error"
    assert response.error == "Vector database unavailable"


def test_both_agents_success():
    result = {
        "route": "both",
        "analyst_result": {
            "final_answer": "Revenue is ₹10 lakh.",
            "error": "",
        },
        "rag_result": {
            "final_answer": "The policy requires approval.",
            "sources": [],
            "error": "",
        },
        "final_answer": "Combined answer.",
        "sources": [],
        "error": "",
    }

    response = map_supervisor_response("Analyze policy compliance.", result)

    assert response.status == "success"
    assert response.route == "both"


def test_only_analyst_succeeds():
    result = {
        "route": "both",
        "analyst_result": {
            "final_answer": "Revenue is ₹10 lakh.",
            "error": "",
        },
        "rag_result": {},
        "final_answer": "Revenue is ₹10 lakh. RAG failed.",
        "sources": [],
        "error": "RAG execution failed",
    }

    response = map_supervisor_response("Analyze policy compliance.", result)

    assert response.status == "partial"
    assert response.error == "RAG execution failed"


def test_only_rag_succeeds():
    result = {
        "route": "both",
        "analyst_result": {},
        "rag_result": {
            "final_answer": "The policy requires approval.",
            "sources": [],
            "error": "",
        },
        "final_answer": "Policy information retrieved.",
        "sources": [],
        "error": "Analyst execution failed",
    }

    response = map_supervisor_response("Analyze policy compliance.", result)

    assert response.status == "partial"


def test_both_agents_fail():
    result = {
        "route": "both",
        "analyst_result": {},
        "rag_result": {},
        "final_answer": "Both agents failed.",
        "sources": [],
        "error": "Analyst failed; RAG failed",
    }

    response = map_supervisor_response("Analyze policy compliance.", result)

    assert response.status == "error"


def test_normal_clarification():
    result = {
        "route": "clarification",
        "final_answer": (
            "Could you clarify whether your question concerns "
            "business data, internal documentation, or both?"
        ),
        "sources": [],
        "error": "",
    }

    response = map_supervisor_response("Tell me something.", result)

    assert response.status == "success"
    assert response.route == "clarification"
    assert response.error is None


def test_routing_failure():
    result = {
        "route": "clarification",
        "final_answer": "Routing service is temporarily unavailable.",
        "sources": [],
        "error": "Supervisor routing failed",
    }

    response = map_supervisor_response("Show revenue.", result)

    assert response.status == "error"
    assert response.error == "Supervisor routing failed"



from opspilot.rag.generator import SourceReference


def test_mapper_converts_rag_source_references():
    source = SourceReference(
        chunk_id="chunk-001",
        document_id="FIN-GOV-001",
        filename="finance_policy.pdf",
        page_start=2,
        page_end=2,
    )

    result = {
        "route": "rag",
        "final_answer": "Emergency purchases require approval.",
        "rag_result": {"final_answer": "Emergency purchases require approval."},
        "analyst_result": {},
        "sources": [source],
        "error": "",
    }

    response = map_supervisor_response(
        question="What are emergency purchase requirements?",
        result=result,
    )

    assert response.status == "success"
    assert len(response.sources) == 1
    assert response.sources[0].document_id == "FIN-GOV-001"
    assert response.sources[0].filename == "finance_policy.pdf"
    assert response.sources[0].page_start == 2


def test_analyst_empty_answer_is_failure():
    result = {
        "route": "analyst",
        "analyst_result": {
            "final_answer": "",
            "error": "",
        },
        "final_answer": "",
        "sources": [],
        "error": "",
    }

    response = map_supervisor_response("Show revenue.", result)

    assert response.status == "error"


def test_rag_empty_answer_is_failure():
    result = {
        "route": "rag",
        "rag_result": {
            "final_answer": "",
            "sources": [],
            "error": "",
        },
        "final_answer": "",
        "sources": [],
        "error": "",
    }

    response = map_supervisor_response("Explain expenses.", result)

    assert response.status == "error"


def test_both_with_empty_analyst_answer_is_partial():
    result = {
        "route": "both",
        "analyst_result": {
            "final_answer": "",
            "error": "",
        },
        "rag_result": {
            "final_answer": "Approval is required.",
            "sources": [],
            "error": "",
        },
        "final_answer": "Approval is required.",
        "sources": [],
        "error": "",
    }

    response = map_supervisor_response(
        "Analyze business and policy data.",
        result,
    )

    assert response.status == "partial"