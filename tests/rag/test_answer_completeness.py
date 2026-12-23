
import pytest

from opspilot.rag.answer_evaluation import (
    evaluate_answer_completeness,
)



def test_all_required_facts_are_present():
    answer = (
        "Both require escalation to the COO. "
        "OPS-POL-001 covers substantial financial exposure "
        "and safety concerns. "
        "OPS-SOP-001 covers significant shipment disruption "
        "and recurring control failures."
    )

    required_facts = [
        "Both require escalation to the COO",
        "OPS-POL-001 covers substantial financial exposure",
        "OPS-POL-001 covers safety concerns",
        "OPS-SOP-001 covers significant shipment disruption",
        "OPS-SOP-001 covers recurring control failures",
    ]

    fact_aliases = {
        "OPS-POL-001 covers safety concerns": [
            "and safety concerns"
        ],
        "OPS-SOP-001 covers recurring control failures": [
            "and recurring control failures"
        ],
    }

    result = evaluate_answer_completeness(
        answer,
        required_facts,
        fact_aliases,
    )

    assert result.completeness == 1.0
    assert result.is_complete is True
    assert result.missing_facts == ()



def test_missing_facts_are_identified():
    answer = "Both require escalation to the COO."

    required_facts = [
        "Both require escalation to the COO",
        "OPS-POL-001 covers safety concerns",
    ]

    result = evaluate_answer_completeness(
        answer,
        required_facts,
    )

    assert result.completeness == 0.5
    assert len(result.matched_facts) == 1
    assert len(result.missing_facts) == 1
    assert result.is_complete is False


def test_matching_is_case_insensitive():
    result = evaluate_answer_completeness(
        "The COO must approve this.",
        ["the coo must approve this."],
    )

    assert result.completeness == 1.0


def test_matching_normalizes_whitespace():
    result = evaluate_answer_completeness(
        "The COO must approve this.",
        ["The COO   must approve this."],
    )

    assert result.completeness == 1.0


def test_empty_required_facts_has_full_completeness():
    result = evaluate_answer_completeness(
        "Any generated answer.",
        [],
    )

    assert result.completeness == 1.0
    assert result.is_complete is True


def test_empty_answer_has_zero_completeness():
    result = evaluate_answer_completeness(
        "",
        ["COO approval is required"],
    )

    assert result.completeness == 0.0


def test_rejects_non_string_answer():
    with pytest.raises(ValueError, match="Answer must be a string"):
        evaluate_answer_completeness(None, [])


def test_rejects_non_list_required_facts():
    with pytest.raises(ValueError, match="Required facts must be a list"):
        evaluate_answer_completeness("Some answer", "not a list")


def test_rejects_empty_required_fact():
    with pytest.raises(ValueError, match="non-empty strings"):
        evaluate_answer_completeness(
            "Some answer",
            ["   "],
        )
