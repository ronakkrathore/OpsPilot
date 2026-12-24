
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from opspilot.rag.pdf_extractor import (
    ExtractedDocument,
    PDFExtractionError,
    extract_knowledge_base,
    extract_pdf,
)


def make_reader(pages, encrypted=False):
    reader = MagicMock()
    reader.is_encrypted = encrypted
    reader.pages = pages
    return reader


def make_page(text):
    page = MagicMock()
    page.extract_text.return_value = text
    return page


def test_extract_pdf_success(tmp_path):
    pdf_path = tmp_path / "finance" / "FIN-001_policy.pdf"
    pdf_path.parent.mkdir()
    pdf_path.touch()

    reader = make_reader([
        make_page("First page content"),
        make_page("Second page content"),
    ])

    with patch(
        "opspilot.rag.pdf_extractor.PdfReader",
        return_value=reader,
    ):
        result = extract_pdf(pdf_path)

    assert isinstance(result, ExtractedDocument)
    assert result.document_id == "FIN-001"
    assert result.filename == "FIN-001_policy.pdf"
    assert result.department == "finance"
    assert result.page_count == 2
    assert result.pages == (
        "First page content",
        "Second page content",
    )
    assert result.text == "First page content\n\nSecond page content"


def test_extracted_document_text_ignores_empty_pages():
    document = ExtractedDocument(
        document_id="DOC-001",
        filename="DOC-001_test.pdf",
        department="finance",
        source_path="/tmp/test.pdf",
        page_count=3,
        pages=("First page", "", "Third page"),
    )

    assert document.text == "First page\n\nThird page"


def test_extracted_document_text_empty():
    document = ExtractedDocument(
        document_id="DOC-001",
        filename="DOC-001_test.pdf",
        department="finance",
        source_path="/tmp/test.pdf",
        page_count=1,
        pages=("",),
    )

    assert document.text == ""


def test_extract_pdf_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        extract_pdf(tmp_path / "missing.pdf")


def test_extract_pdf_rejects_non_pdf(tmp_path):
    file_path = tmp_path / "document.txt"
    file_path.touch()

    with pytest.raises(ValueError, match="Expected a PDF"):
        extract_pdf(file_path)


def test_extract_pdf_encrypted(tmp_path):
    pdf_path = tmp_path / "DOC-001_test.pdf"
    pdf_path.touch()

    with patch(
        "opspilot.rag.pdf_extractor.PdfReader",
        return_value=make_reader([], encrypted=True),
    ):
        with pytest.raises(PDFExtractionError, match="Encrypted PDF"):
            extract_pdf(pdf_path)


def test_extract_pdf_no_extractable_text(tmp_path):
    pdf_path = tmp_path / "DOC-001_test.pdf"
    pdf_path.touch()

    with patch(
        "opspilot.rag.pdf_extractor.PdfReader",
        return_value=make_reader([
            make_page(None),
            make_page(""),
        ]),
    ):
        with pytest.raises(
            PDFExtractionError,
            match="No extractable text",
        ):
            extract_pdf(pdf_path)


def test_extract_pdf_wraps_reader_errors(tmp_path):
    pdf_path = tmp_path / "DOC-001_test.pdf"
    pdf_path.touch()

    with patch(
        "opspilot.rag.pdf_extractor.PdfReader",
        side_effect=RuntimeError("Reader failed"),
    ):
        with pytest.raises(
            PDFExtractionError,
            match="Failed to extract",
        ):
            extract_pdf(pdf_path)


def test_extract_pdf_uses_first_filename_segment(tmp_path):
    pdf_path = tmp_path / "DOC-001_extra_details.pdf"
    pdf_path.touch()

    with patch(
        "opspilot.rag.pdf_extractor.PdfReader",
        return_value=make_reader([make_page("Content")]),
    ):
        result = extract_pdf(pdf_path)

    assert result.document_id == "DOC-001"


def test_extract_knowledge_base_missing_directory(tmp_path):
    with pytest.raises(FileNotFoundError):
        extract_knowledge_base(tmp_path / "missing")


def test_extract_knowledge_base_no_pdfs(tmp_path):
    (tmp_path / "notes.txt").touch()

    with pytest.raises(ValueError, match="No PDF documents"):
        extract_knowledge_base(tmp_path)


def test_extract_knowledge_base_recursive_sorted(tmp_path):
    finance = tmp_path / "finance"
    hr = tmp_path / "hr"
    finance.mkdir()
    hr.mkdir()

    pdf_paths = [
        finance / "FIN-002_second.pdf",
        hr / "HR-001_first.pdf",
        finance / "FIN-001_first.pdf",
    ]

    for path in pdf_paths:
        path.touch()

    def fake_extract(path):
        return ExtractedDocument(
            document_id=path.stem.split("_")[0],
            filename=path.name,
            department=path.parent.name,
            source_path=str(path),
            page_count=1,
            pages=("Content",),
        )

    with patch(
        "opspilot.rag.pdf_extractor.extract_pdf",
        side_effect=fake_extract,
    ) as mocked:
        documents = extract_knowledge_base(tmp_path)

    assert [doc.filename for doc in documents] == [
        "FIN-001_first.pdf",
        "FIN-002_second.pdf",
        "HR-001_first.pdf",
    ]
    assert mocked.call_count == 3
