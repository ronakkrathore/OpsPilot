from opspilot.rag.chunker import chunk_document
from opspilot.rag.pdf_extractor import ExtractedDocument
from opspilot.rag.chunker import _is_heading
from opspilot.rag.chunker import _is_repeated_header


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