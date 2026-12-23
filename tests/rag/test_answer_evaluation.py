
import pytest

from opspilot.rag.answer_evaluation import (
    Citation,
    evaluate_citations,
    extract_citations,
    evaluate_abstention,
    is_abstention,
)
from opspilot.rag.generator import GeneratedAnswer
from opspilot.rag.retriever import RetrievedChunk


@pytest.fixture
def retrieved_chunks():
    return [
        RetrievedChunk(
            chunk_id="OPS-POL-001-P007-C0001",
            document_id="OPS-POL-001",
            filename="OPS-POL-001.pdf",
            department="operations",
            page_start=7,
            page_end=7,
            section_heading="Incident Escalation",
            text="Level 3 incidents require COO escalation.",
            similarity=0.95,
        ),
        RetrievedChunk(
            chunk_id="OPS-SOP-001-P007-C0001",
            document_id="OPS-SOP-001",
            filename="OPS-SOP-001.pdf",
            department="operations",
            page_start=7,
            page_end=7,
            section_heading="Fulfilment Exceptions",
            text="Level 3 fulfilment exceptions require escalation.",
            similarity=0.91,
        ),
    ]


def test_extract_single_citation():
    answer = "Escalate to the COO [OPS-POL-001, page 7]."

    citations = extract_citations(answer)

    assert citations == (
        Citation("OPS-POL-001", 7),
    )


def test_extract_multiple_citations():
    answer = (
        "Operational incidents [OPS-POL-001, page 7]. "
        "Fulfilment exceptions [OPS-SOP-001, page 7]."
    )

    citations = extract_citations(answer)

    assert citations == (
        Citation("OPS-POL-001", 7),
        Citation("OPS-SOP-001", 7),
    )


def test_extract_citations_is_case_insensitive():
    answer = "Evidence [OPS-POL-001, PAGE 7]."

    assert extract_citations(answer) == (
        Citation("OPS-POL-001", 7),
    )


def test_extract_citations_rejects_non_string():
    with pytest.raises(ValueError, match="Answer must be a string"):
        extract_citations(None)


def test_valid_citations_are_recognized(retrieved_chunks):
    generated = GeneratedAnswer(
        answer=(
            "Operational incidents [OPS-POL-001, page 7]. "
            "Fulfilment exceptions [OPS-SOP-001, page 7]."
        ),
        sources=(),
    )

    result = evaluate_citations(generated, retrieved_chunks)

    assert len(result.valid_citations) == 2
    assert result.invalid_citations == ()
    assert result.citation_validity == 1.0


def test_invalid_document_citation_is_detected(retrieved_chunks):
    generated = GeneratedAnswer(
        answer="See [HR-POL-001, page 7].",
        sources=(),
    )

    result = evaluate_citations(generated, retrieved_chunks)

    assert result.valid_citations == ()
    assert result.invalid_citations == (
        Citation("HR-POL-001", 7),
    )
    assert result.citation_validity == 0.0


def test_invalid_page_citation_is_detected(retrieved_chunks):
    generated = GeneratedAnswer(
        answer="See [OPS-POL-001, page 99].",
        sources=(),
    )

    result = evaluate_citations(generated, retrieved_chunks)

    assert result.valid_citations == ()
    assert result.invalid_citations == (
        Citation("OPS-POL-001", 99),
    )


def test_answer_without_citations_has_zero_validity(retrieved_chunks):
    generated = GeneratedAnswer(
        answer="Level 3 incidents require escalation.",
        sources=(),
    )

    result = evaluate_citations(generated, retrieved_chunks)

    assert result.citations == ()
    assert result.citation_validity == 0.0


def test_page_ranges_are_supported(retrieved_chunks):
    retrieved_chunks[0] = RetrievedChunk(
        chunk_id="OPS-POL-001-P006-008-C0001",
        document_id="OPS-POL-001",
        filename="OPS-POL-001.pdf",
        department="operations",
        page_start=6,
        page_end=8,
        section_heading="Incident Escalation",
        text="Level 3 incidents require COO escalation.",
        similarity=0.95,
    )

    generated = GeneratedAnswer(
        answer="See [OPS-POL-001, page 8].",
        sources=(),
    )

    result = evaluate_citations(generated, retrieved_chunks)

    assert len(result.valid_citations) == 1
    assert result.invalid_citations == ()



@pytest.mark.parametrize("answer", ["【OPS-POL-001, p.3】", "[OPS-POL-001, page 3]"])
def test_extract_both_citation_formats(answer):
    assert extract_citations(answer) == (Citation("OPS-POL-001", 3),)


def test_extract_multiple_generated_citations_and_unicode_hyphen():
    assert extract_citations("【FIN‑GOV‑001, p.3】 【FIN-POL-001, p.4】") == (
        Citation("FIN-GOV-001", 3), Citation("FIN-POL-001", 4),
    )


def test_extract_mixed_citation_formats():
    assert extract_citations("[OPS-POL-001, page 7] 【OPS-SOP-001, p.7】") == (
        Citation("OPS-POL-001", 7), Citation("OPS-SOP-001", 7),
    )


def test_arbitrary_brackets_are_not_citations():
    assert extract_citations("[Source 1] [p.3] [OPS-POL-001, page x]") == ()
