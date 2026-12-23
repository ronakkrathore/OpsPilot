
import pytest

from opspilot.rag.evaluation import evaluate_retrieval
from opspilot.rag.retriever import RetrievedChunk
from scripts.validate_rag_evaluation import normalise


def make_chunk(
    document_id: str,
    page_start: int = 1,
    page_end: int = 1,
    similarity: float = 0.9,
    text: str = "Example retrieved text",
) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=f"{document_id}-chunk",
        document_id=document_id,
        filename=f"{document_id}.pdf",
        department="Finance",
        page_start=page_start,
        page_end=page_end,
        section_heading=None,
        text=text,
        similarity=similarity,
    )


def make_question(
    question_id: str = "RAG-001",
    answerable: bool = True,
    expected_sources: list[str] | None = None,
    supporting_passages: list[dict] | None = None,
) -> dict:
    return {
        "id": question_id,
        "question": "Example question?",
        "expected_answer": "Example answer",
        "expected_sources": expected_sources or [],
        "supporting_passages": supporting_passages or [],
        "category": "test",
        "answerable": answerable,
    }


def test_perfect_retrieval():
    questions = [
        make_question(
            expected_sources=["FIN-GOV-001", "PROC-POL-001"],
            supporting_passages=[
                {
                    "document_id": "FIN-GOV-001",
                    "page_start": 3,
                    "page_end": 3,
                    "text": "Finance must approve the transaction.",
                },
                {
                    "document_id": "PROC-POL-001",
                    "page_start": 4,
                    "page_end": 4,
                    "text": "Supplier onboarding requires approval.",
                },
            ],
        )
    ]

    retrieved = {
        "RAG-001": [
            make_chunk(
                "FIN-GOV-001",
                3,
                3,
                text="Finance must approve the transaction.",
            ),
            make_chunk(
                "PROC-POL-001",
                4,
                4,
                text="Supplier onboarding requires approval.",
            ),
        ]
    }

    result = evaluate_retrieval(questions, retrieved, k_values=(1, 2))

    assert result["metrics"]["@1"]["document_recall"] == 0.5
    assert result["metrics"]["@2"]["document_recall"] == 1.0
    assert result["metrics"]["@2"]["hit_rate"] == 1.0
    assert result["metrics"]["@2"]["page_coverage"] == 1.0
    assert result["metrics"]["@2"]["passage_recall"] == 1.0
    assert result["mrr"] == 1.0


def test_partial_retrieval():
    questions = [
        make_question(
            expected_sources=["FIN-GOV-001", "PROC-POL-001"]
        )
    ]

    retrieved = {
        "RAG-001": [
            make_chunk("FIN-GOV-001"),
            make_chunk("IT-POL-001"),
        ]
    }

    result = evaluate_retrieval(questions, retrieved, k_values=(1, 2))

    assert result["metrics"]["@1"]["document_recall"] == 0.5
    assert result["metrics"]["@2"]["document_recall"] == 0.5
    assert result["metrics"]["@2"]["hit_rate"] == 1.0


def test_no_expected_source_retrieved():
    questions = [
        make_question(expected_sources=["FIN-GOV-001"])
    ]

    retrieved = {
        "RAG-001": [make_chunk("IT-POL-001")]
    }

    result = evaluate_retrieval(questions, retrieved)

    assert result["metrics"]["@5"]["document_recall"] == 0.0
    assert result["metrics"]["@5"]["hit_rate"] == 0.0
    assert result["mrr"] == 0.0


def test_mrr_uses_first_expected_document_rank():
    questions = [
        make_question(
            expected_sources=["FIN-GOV-001", "PROC-POL-001"]
        )
    ]

    retrieved = {
        "RAG-001": [
            make_chunk("IT-POL-001"),
            make_chunk("OPS-POL-001"),
            make_chunk("PROC-POL-001"),
            make_chunk("FIN-GOV-001"),
        ]
    }

    result = evaluate_retrieval(questions, retrieved)

    assert result["mrr"] == pytest.approx(1 / 3)


def test_passage_coverage_uses_page_overlap():
    questions = [
        make_question(
            expected_sources=["FIN-GOV-001"],
            supporting_passages=[
                {
                    "document_id": "FIN-GOV-001",
                    "page_start": 3,
                    "page_end": 3,
                    "text": "First supporting passage.",
                },
                {
                    "document_id": "FIN-GOV-001",
                    "page_start": 7,
                    "page_end": 7,
                    "text": "Second supporting passage.",
                },
            ],
        )
    ]

    retrieved = {
        "RAG-001": [
            make_chunk("FIN-GOV-001", 2, 4),
        ]
    }

    result = evaluate_retrieval(questions, retrieved)

    assert result["metrics"]["@5"]["page_coverage"] == 0.5


def test_unanswerable_questions_are_reported_separately():
    questions = [
        make_question(
            question_id="RAG-001",
            expected_sources=["FIN-GOV-001"],
        ),
        make_question(
            question_id="RAG-048",
            answerable=False,
        ),
    ]

    retrieved = {
        "RAG-001": [make_chunk("FIN-GOV-001")],
        "RAG-048": [
            make_chunk("IT-POL-001", similarity=0.72),
        ],
    }

    result = evaluate_retrieval(questions, retrieved)

    assert result["answerable_questions"] == 1
    assert result["unanswerable_questions"] == 1
    assert len(result["unanswerable_diagnostics"]) == 1
    assert result["unanswerable_diagnostics"][0]["id"] == "RAG-048"
    assert result["unanswerable_diagnostics"][0]["top_similarity"] == 0.72


def test_invalid_k_values_are_rejected():
    questions = [
        make_question(expected_sources=["FIN-GOV-001"])
    ]

    with pytest.raises(ValueError, match="positive integer"):
        evaluate_retrieval(questions, {}, k_values=(1, 0))


def test_answerable_question_requires_expected_sources():
    questions = [
        make_question(expected_sources=[])
    ]

    with pytest.raises(ValueError, match="no expected sources"):
        evaluate_retrieval(questions, {})


def test_passage_recall_matches_normalized_text():
    questions = [
        make_question(
            expected_sources=["FIN-GOV-001"],
            supporting_passages=[
                {
                    "document_id": "FIN-GOV-001",
                    "page_start": 3,
                    "page_end": 3,
                    "text": "Finance must validate supplier invoices.",
                }
            ],
        )
    ]

    retrieved = {
        "RAG-001": [
            make_chunk(
                "FIN-GOV-001",
                text="FINANCE MUST VALIDATE\nSUPPLIER   INVOICES.",
            )
        ]
    }

    result = evaluate_retrieval(questions, retrieved)

    assert result["metrics"]["@5"]["passage_recall"] == 1.0


def test_passage_recall_requires_correct_document():
    questions = [
        make_question(
            expected_sources=["FIN-GOV-001"],
            supporting_passages=[
                {
                    "document_id": "FIN-GOV-001",
                    "page_start": 3,
                    "page_end": 3,
                    "text": "Finance must validate supplier invoices.",
                }
            ],
        )
    ]

    retrieved = {
        "RAG-001": [
            make_chunk(
                "IT-POL-001",
                text="Finance must validate supplier invoices.",
            )
        ]
    }

    result = evaluate_retrieval(questions, retrieved)

    assert result["metrics"]["@5"]["passage_recall"] == 0.0


def test_passage_recall_does_not_credit_unrelated_text_on_same_page():
    questions = [
        make_question(
            expected_sources=["FIN-GOV-001"],
            supporting_passages=[
                {
                    "document_id": "FIN-GOV-001",
                    "page_start": 3,
                    "page_end": 3,
                    "text": "Finance must validate supplier invoices.",
                }
            ],
        )
    ]

    retrieved = {
        "RAG-001": [
            make_chunk(
                "FIN-GOV-001",
                3,
                3,
                text="Finance reviews monthly expenditure reports.",
            )
        ]
    }

    result = evaluate_retrieval(questions, retrieved)

    assert result["metrics"]["@5"]["page_coverage"] == 1.0
    assert result["metrics"]["@5"]["passage_recall"] == 0.0


def test_passage_recall_returns_zero_when_passage_is_missing():
    questions = [
        make_question(
            expected_sources=["FIN-GOV-001"],
            supporting_passages=[
                {
                    "document_id": "FIN-GOV-001",
                    "page_start": 3,
                    "page_end": 3,
                    "text": "Finance must validate supplier invoices.",
                }
            ],
        )
    ]

    retrieved = {
        "RAG-001": [
            make_chunk(
                "FIN-GOV-001",
                text="Finance reviews monthly expenditure reports.",
            )
        ]
    }

    result = evaluate_retrieval(questions, retrieved)

    assert result["metrics"]["@5"]["passage_recall"] == 0.0


def test_passage_recall_returns_none_without_supporting_passages():
    questions = [
        make_question(
            expected_sources=["FIN-GOV-001"],
            supporting_passages=[],
        )
    ]

    retrieved = {
        "RAG-001": [make_chunk("FIN-GOV-001")]
    }

    result = evaluate_retrieval(questions, retrieved)

    assert result["metrics"]["@5"]["passage_recall"] is None

def test_normalize_del_character_as_whitespace():
    assert normalise(
        "First sentence.\x7fSecond sentence."
    ) == "First sentence. Second sentence."