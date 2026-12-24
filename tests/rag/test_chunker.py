from opspilot.rag.pdf_extractor import ExtractedDocument
from opspilot.rag.chunker import (
    chunk_document,
    chunk_documents,
    _is_heading,
    _is_repeated_header,
    _clean_line,
    _get_heading_level,
    _word_overlap,
    _split_long_text,
    _clean_page_text,
)

def make_document(pages: tuple[str, ...]) -> ExtractedDocument:
    return ExtractedDocument(
        document_id="TEST-001",
        filename="test.pdf",
        department="testing",
        source_path="test.pdf",
        page_count=len(pages),
        pages=pages,
    )


def test_merges_sentence_continuation_across_pages():
    document = make_document(
        (
            "1. Recruitment\n"
            "Hiring managers must disclose any relationship "
            "that could reasonably create a",

            "conflict of interest.\n"
            "2. Candidate Selection\n"
            "Selection must follow documented criteria.",
        )
    )

    chunks = chunk_document(document)

    merged = next(
        chunk for chunk in chunks
        if "conflict of interest" in chunk.text
    )

    assert merged.page_start == 1
    assert merged.page_end == 2
    assert (
        "create a conflict of interest."
        in merged.text
    )

def test_normal_chunk_has_same_start_and_end_page():
    document = make_document(
        (
            "1. Purpose\n"
            "This policy defines the purpose and scope.\n"
            "2. Responsibilities\n"
            "Managers are responsible for implementation.",
        )
    )

    chunks = chunk_document(document)

    assert len(chunks) >= 1

    for chunk in chunks:
        assert chunk.page_start == 1
        assert chunk.page_end == 1
        assert chunk.page_number == 1

def test_chunks_never_exceed_max_chars():
    long_text = " ".join(
        ["Recruitment procedures must be documented and reviewed."] * 100
    )

    document = make_document(
        ("1. Recruitment\n" + long_text,)
    )

    chunks = chunk_document(
        document,
        max_chars=500,
        overlap_chars=50,
    )

    assert len(chunks) > 1
    assert all(len(chunk.text) <= 500 for chunk in chunks)

def test_recognizes_numbered_section_headings():
    assert _is_heading("1. Purpose")
    assert _is_heading("4. Customer Support Principles")
    assert _is_heading("4.1 Respect and Professionalism")


def test_does_not_recognize_workflow_steps_as_headings():
    assert not _is_heading("1 Identify candidate requirements")
    assert not _is_heading("6 Document candidate recommendation")
    assert not _is_heading("Review supplier documentation")

def test_detects_repeated_pdf_headers():
    assert _is_repeated_header(
        "NORTHSTAR RETAIL PVT. LTD. INTERNAL DOCUMENT"
    )
    assert _is_repeated_header(
        "NORTHSTAR RETAIL PVT. LTD. | ORG-GOV-001 INTERNAL"
    )
    assert _is_repeated_header(
        "Northstar Retail Pvt. Ltd. | Controlled Document Page 3"
    )
    assert _is_repeated_header(
        "Version 1.0 | Effective 1 January 2027 Page 2"
    )


def test_does_not_remove_normal_document_content():
    assert not _is_repeated_header(
        "The policy becomes effective on 1 January 2027."
    )

def test_subsection_chunk_retains_parent_heading():
    document = make_document(
        (
            "4. Employee Responsibilities\n"
            "4.1 Confidentiality\n"
            "Employees must protect confidential company information.",
        )
    )

    chunks = chunk_document(document)

    subsection = next(
        chunk for chunk in chunks
        if "4.1 Confidentiality" in chunk.text
    )

    assert "4. Employee Responsibilities" in subsection.text
    assert subsection.section_heading == "4.1 Confidentiality"


def test_clean_line_normalizes_whitespace_and_control_characters():
    result = _clean_line("  Hello\u00a0world\x00\t again  ")

    assert result == "Hello world again"


def test_get_heading_level():
    assert _get_heading_level("1. Purpose") == 1
    assert _get_heading_level("4.1 Confidentiality") == 2
    assert _get_heading_level("4.1.2 Data Handling") == 3
    assert _get_heading_level("Normal paragraph") == 0


def test_word_overlap_returns_complete_words():
    result = _word_overlap(
        "The company follows documented recruitment procedures",
        35,
    )

    assert result == "documented recruitment procedures"
    assert len(result) <= 35


def test_word_overlap_handles_non_positive_limit():
    assert _word_overlap("Some text", 0) == ""
    assert _word_overlap("Some text", -5) == ""


def test_split_long_text_splits_at_sentence_boundaries():
    pieces = _split_long_text(
        "First sentence. Second sentence.",
        20,
    )

    assert pieces == [
        "First sentence.",
        "Second sentence.",
    ]


def test_split_long_text_splits_at_word_boundaries():
    pieces = _split_long_text(
        "alpha beta gamma delta",
        10,
    )

    assert pieces == ["alpha beta", "gamma", "delta"]
    assert all(len(piece) <= 10 for piece in pieces)


def test_split_long_text_handles_extremely_long_words():
    pieces = _split_long_text(
        "abcdefghijkl",
        5,
    )

    assert pieces == ["abcde", "fghij", "kl"]


def test_split_long_text_rejects_invalid_limit():
    import pytest

    with pytest.raises(ValueError):
        _split_long_text("Some text", 0)


def test_clean_page_text_removes_headers_and_preserves_paragraphs():
    result = _clean_page_text(
        "NORTHSTAR RETAIL PVT. LTD. INTERNAL DOCUMENT\n"
        "First wrapped line\n"
        "continues here.\n"
        "\n"
        "Northstar Retail Pvt. Ltd. | Controlled Document Page 2\n"
        "Second paragraph."
    )

    assert result == [
        "First wrapped line continues here.",
        "Second paragraph.",
    ]


def test_chunk_documents_processes_multiple_documents():
    documents = [
        make_document(("1. Purpose\nFirst document content.",)),
        ExtractedDocument(
            document_id="TEST-002",
            filename="second.pdf",
            department="finance",
            source_path="second.pdf",
            page_count=1,
            pages=("1. Scope\nSecond document content.",),
        ),
    ]

    chunks = chunk_documents(documents)

    assert len(chunks) == 2
    assert chunks[0].document_id == "TEST-001"
    assert chunks[1].document_id == "TEST-002"


def test_chunk_document_rejects_invalid_max_chars():
    import pytest

    document = make_document(("Some content.",))

    with pytest.raises(ValueError, match="max_chars"):
        chunk_document(document, max_chars=0)


def test_chunk_document_rejects_invalid_overlap():
    import pytest

    document = make_document(("Some content.",))

    with pytest.raises(ValueError, match="overlap_chars"):
        chunk_document(document, max_chars=100, overlap_chars=100)


def test_section_boundaries_prevent_overlap():
    document = make_document((
        "1. Recruitment\n"
        "Recruitment procedures must be documented and approved.\n"
        "2. Selection\n"
        "Selection procedures must follow documented criteria.",
    ))

    chunks = chunk_document(
        document,
        max_chars=80,
        overlap_chars=20,
    )

    recruitment = next(c for c in chunks if "Recruitment procedures" in c.text)
    selection = next(c for c in chunks if "Selection procedures" in c.text)

    assert recruitment.section_heading == "1. Recruitment"
    assert selection.section_heading == "2. Selection"
    assert "Recruitment procedures" not in selection.text


def test_heading_without_body_is_preserved():
    document = make_document((
        "1. Introduction\n"
        "2. Scope\n"
        "This policy applies to all departments.",
    ))

    chunks = chunk_document(document)

    assert any("1. Introduction" in chunk.text for chunk in chunks)
    assert any("2. Scope" in chunk.text for chunk in chunks)


def test_final_heading_without_body_is_preserved():
    document = make_document((
        "1. Introduction\n"
        "This policy introduces the requirements.\n"
        "2. Appendix",
    ))

    chunks = chunk_document(document)

    assert any(
        chunk.text == "2. Appendix"
        for chunk in chunks
    )


def test_chunk_index_is_sequential():
    document = make_document((
        "1. Recruitment\n"
        + ("Recruitment procedures must be documented. " * 15),
    ))

    chunks = chunk_document(
        document,
        max_chars=100,
        overlap_chars=10,
    )

    assert [chunk.chunk_index for chunk in chunks] == list(range(len(chunks)))


def test_empty_document_returns_no_chunks():
    document = make_document(("", "", ""))

    assert chunk_document(document) == []


def test_chunk_documents_returns_empty_for_empty_input():
    assert chunk_documents([]) == []
