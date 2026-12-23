import pytest
from opspilot.rag.evaluation_pipeline import (
    QuestionEvaluationInput,
    evaluate_rag_answers,
)
from opspilot.rag.generator import GeneratedAnswer
from opspilot.rag.retriever import RetrievedChunk


def create_retrieved_chunk():
    return RetrievedChunk(
        chunk_id="chunk-001",
        document_id="DOC-001",
        filename="policy.pdf",
        department="operations",
        page_start=2,
        page_end=2,
        section_heading="Approval Policy",
        text="Purchase requires approval.",
        similarity=0.95,
    )


def test_evaluate_rag_answers_successfully():
    evaluation_questions = [
        {
            "id": "RAG-001",
            "question": "What approval is required?",
            "answerable": True,
            "required_facts": [
                "Purchase requires approval",
            ],
            "fact_aliases": {},
        },
        {
            "id": "RAG-002",
            "question": "What is the universal payment deadline?",
            "answerable": False,
            "required_facts": [],
            "fact_aliases": {},
        },
    ]

    answerable_input = QuestionEvaluationInput(
        question_id="RAG-001",
        generated_answer=GeneratedAnswer(
            answer=(
                "Purchase requires approval. "
                "[DOC-001, page 2]"
            ),
            sources=(),
        ),
        retrieved_chunks=(create_retrieved_chunk(),),
    )

    unanswerable_input = QuestionEvaluationInput(
        question_id="RAG-002",
        generated_answer=GeneratedAnswer(
            answer=(
                "The available documentation is insufficient "
                "to establish a universal payment deadline."
            ),
            sources=(),
        ),
        retrieved_chunks=(),
    )

    report = evaluate_rag_answers(
        evaluation_questions=evaluation_questions,
        generated_inputs=[
            answerable_input,
            unanswerable_input,
        ],
    )

    # Dataset summary
    assert report.total_questions == 2
    assert report.answerable_questions == 1
    assert report.unanswerable_questions == 1
    assert report.generated_answers == 2

    # Citation metrics
    assert report.citation_metrics.total_citations == 1
    assert report.citation_metrics.valid_citations == 1
    assert report.citation_metrics.invalid_citations == 0
    assert report.citation_metrics.citation_validity == 1.0
    assert report.citation_metrics.questions_without_citations == 1

    # Abstention metrics
    assert report.abstention_metrics.true_abstentions == 1
    assert report.abstention_metrics.false_abstentions == 0
    assert report.abstention_metrics.missed_abstentions == 0
    assert report.abstention_metrics.correct_answers == 1
    assert report.abstention_metrics.accuracy == 1.0

    # Completeness metrics
    assert report.completeness_metrics.evaluated_questions == 1
    assert report.completeness_metrics.total_required_facts == 1
    assert report.completeness_metrics.matched_facts == 1
    assert report.completeness_metrics.missing_facts == 0
    assert report.completeness_metrics.average_completeness == 1.0

    # Per-question results
    assert len(report.question_results) == 2
    assert report.question_results[0].completeness is not None
    assert report.question_results[1].completeness is None

def test_missing_generated_answer_raises_error():
    questions = [
        {
            "id": "RAG-001",
            "answerable": True,
            "required_facts": [],
            "fact_aliases": {},
        }
    ]

    with pytest.raises(ValueError, match="Missing generated answers"):
        evaluate_rag_answers(
            evaluation_questions=questions,
            generated_inputs=[],
        )

def test_unknown_generated_answer_id_raises_error():
    questions = [
        {
            "id": "RAG-001",
            "answerable": True,
            "required_facts": [],
            "fact_aliases": {},
        }
    ]

    generated = QuestionEvaluationInput(
        question_id="RAG-999",
        generated_answer=GeneratedAnswer(
            answer="Some answer.",
            sources=(),
        ),
        retrieved_chunks=(),
    )

    with pytest.raises(ValueError, match="Unknown generated answer IDs"):
        evaluate_rag_answers(
            evaluation_questions=questions,
            generated_inputs=[generated],
        )

def test_duplicate_evaluation_question_ids_raise_error():
    questions = [
        {
            "id": "RAG-001",
            "answerable": True,
            "required_facts": [],
            "fact_aliases": {},
        },
        {
            "id": "RAG-001",
            "answerable": True,
            "required_facts": [],
            "fact_aliases": {},
        },
    ]

    with pytest.raises(ValueError, match="Duplicate evaluation question ID"):
        evaluate_rag_answers(
            evaluation_questions=questions,
            generated_inputs=[],
        )

def test_duplicate_generated_answer_ids_raise_error():
    questions = [
        {
            "id": "RAG-001",
            "answerable": True,
            "required_facts": [],
            "fact_aliases": {},
        }
    ]

    generated = QuestionEvaluationInput(
        question_id="RAG-001",
        generated_answer=GeneratedAnswer(
            answer="Some answer.",
            sources=(),
        ),
        retrieved_chunks=(),
    )

    with pytest.raises(ValueError, match="Duplicate generated answer ID"):
        evaluate_rag_answers(
            evaluation_questions=questions,
            generated_inputs=[generated, generated],
        )

def test_invalid_required_facts_type_raises_error():
    questions = [
        {
            "id": "RAG-001",
            "answerable": True,
            "required_facts": "This should be a list",
            "fact_aliases": {},
        }
    ]

    with pytest.raises(ValueError, match="Invalid required_facts"):
        evaluate_rag_answers(
            evaluation_questions=questions,
            generated_inputs=[],
        )

def test_invalid_fact_aliases_type_raises_error():
    questions = [
        {
            "id": "RAG-001",
            "answerable": True,
            "required_facts": [],
            "fact_aliases": [],
        }
    ]

    with pytest.raises(ValueError, match="Invalid fact_aliases"):
        evaluate_rag_answers(
            evaluation_questions=questions,
            generated_inputs=[],
        )

def test_alias_keys_must_match_required_facts():
    questions = [
        {
            "id": "RAG-001",
            "answerable": True,
            "required_facts": ["Approval required"],
            "fact_aliases": {
                "Unknown fact": ["Some alternative"],
            },
        }
    ]

    with pytest.raises(ValueError, match="Fact alias keys must match"):
        evaluate_rag_answers(questions, [])


def test_unanswerable_questions_must_have_empty_facts():
    questions = [
        {
            "id": "RAG-001",
            "answerable": False,
            "required_facts": ["Some fact"],
            "fact_aliases": {},
        }
    ]

    with pytest.raises(ValueError, match="must have empty"):
        evaluate_rag_answers(questions, [])