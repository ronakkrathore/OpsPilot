
import pytest

from opspilot.rag.answer_evaluation import (
    evaluate_abstention,
    is_abstention,
)
from opspilot.rag.generator import GeneratedAnswer


@pytest.mark.parametrize(
    "answer",
    [
        "The available documentation is insufficient.",
        "The documentation does not contain enough information.",
        "I could not find relevant documentation.",
        "The supplied documentation does not establish a universal deadline.",
        "The available evidence is insufficient to answer this question.",
    ],
)
def test_detects_abstention(answer):
    assert is_abstention(answer) is True


@pytest.mark.parametrize(
    "answer",
    [
        "The policy requires COO approval.",
        "Supplier invoices must be validated before payment.",
        "The approval threshold is ₹10,00,000.",
        "I found the relevant procedure in OPS-SOP-001.",
    ],
)
def test_does_not_detect_abstention(answer):
    assert is_abstention(answer) is False


def test_abstention_detection_is_case_insensitive():
    assert is_abstention(
        "THE AVAILABLE DOCUMENTATION IS INSUFFICIENT."
    ) is True


def test_rejects_non_string_answer():
    with pytest.raises(ValueError, match="Answer must be a string"):
        is_abstention(None)


def test_evaluate_abstention():
    questions = [
        {"id": "RAG-001", "answerable": True},
        {"id": "RAG-002", "answerable": False},
        {"id": "RAG-003", "answerable": False},
        {"id": "RAG-004", "answerable": True},
    ]

    answers = {
        "RAG-001": GeneratedAnswer(
            answer="The policy requires COO approval.",
            sources=(),
        ),
        "RAG-002": GeneratedAnswer(
            answer="The available documentation is insufficient.",
            sources=(),
        ),
        "RAG-003": GeneratedAnswer(
            answer="The deadline is 30 days.",
            sources=(),
        ),
        "RAG-004": GeneratedAnswer(
            answer="The available documentation is insufficient.",
            sources=(),
        ),
    }

    result = evaluate_abstention(questions, answers)

    assert result.true_abstentions == 1
    assert result.missed_abstentions == 1
    assert result.false_abstentions == 1
    assert result.correct_answers == 1
    assert result.total_questions == 4
    assert result.accuracy == 0.5


def test_missing_generated_answer_raises_error():
    questions = [
        {"id": "RAG-001", "answerable": True},
    ]

    with pytest.raises(ValueError, match="Missing generated answer"):
        evaluate_abstention(questions, {})


def test_empty_dataset_has_zero_accuracy():
    result = evaluate_abstention([], {})

    assert result.total_questions == 0
    assert result.accuracy == 0.0
