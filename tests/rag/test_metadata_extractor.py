
from datetime import date

import pytest

from opspilot.rag.metadata_extractor import (
    DocumentMetadata,
    extract_document_metadata,
)
from opspilot.rag.pdf_extractor import ExtractedDocument


def make_document(first_page, document_id="FIN-001", department="finance"):
    return ExtractedDocument(
        document_id=document_id,
        filename=f"{document_id}_policy.pdf",
        department=department,
        source_path="/tmp/policy.pdf",
        page_count=1,
        pages=(first_page,),
    )


def valid_metadata_text():
    return """Document ID FIN-001
Version / Status 2.1 / Approved
Document Owner Finance Director
Effective Date 01 January 2027
Classification Internal
"""


def test_extract_metadata_combined_version_status():
    result = extract_document_metadata(
        make_document(valid_metadata_text())
    )

    assert isinstance(result, DocumentMetadata)
    assert result.document_id == "FIN-001"
    assert result.department == "finance"
    assert result.version == "2.1"
    assert result.status == "Approved"
    assert result.owner == "Finance Director"
    assert result.effective_date == date(2027, 1, 1)
    assert result.classification == "Internal"


def test_extract_metadata_separate_version_and_status():
    text = """Document ID FIN-001
Version 3.0
Status Draft
Document Owner Finance Director
Effective Date 01 Jan 2027
Classification Confidential
"""

    result = extract_document_metadata(make_document(text))

    assert result.version == "3.0"
    assert result.status == "Draft"
    assert result.classification == "Confidential"


def test_extract_metadata_falls_back_to_document_id():
    text = valid_metadata_text().replace(
        "Document ID FIN-001\n", ""
    )

    result = extract_document_metadata(make_document(text))

    assert result.document_id == "FIN-001"


@pytest.mark.parametrize(
    "classification",
    ["Public", "Internal", "Confidential", "Restricted"],
)
def test_extract_metadata_valid_classifications(classification):
    text = valid_metadata_text().replace(
        "Classification Internal",
        f"Classification {classification}",
    )

    result = extract_document_metadata(make_document(text))

    assert result.classification == classification


def test_extract_metadata_invalid_classification():
    text = valid_metadata_text().replace(
        "Classification Internal",
        "Classification Top Secret",
    )

    with pytest.raises(ValueError, match="Invalid classification"):
        extract_document_metadata(make_document(text))


@pytest.mark.parametrize(
    "effective_date, expected",
    [
        ("01 January 2027", date(2027, 1, 1)),
        ("15 Feb 2027", date(2027, 2, 15)),
    ],
)
def test_extract_metadata_date_formats(effective_date, expected):
    text = valid_metadata_text().replace(
        "01 January 2027",
        effective_date,
    )

    result = extract_document_metadata(make_document(text))

    assert result.effective_date == expected


def test_extract_metadata_invalid_date():
    text = valid_metadata_text().replace(
        "01 January 2027",
        "2027-01-01",
    )

    with pytest.raises(ValueError, match="Invalid effective date"):
        extract_document_metadata(make_document(text))


@pytest.mark.parametrize(
    "field",
    [
        "Version / Status 2.1 / Approved",
        "Document Owner Finance Director",
        "Effective Date 01 January 2027",
        "Classification Internal",
    ],
)
def test_extract_metadata_missing_required_fields(field):
    text = valid_metadata_text().replace(field + "\n", "")

    with pytest.raises(ValueError, match="Missing metadata fields"):
        extract_document_metadata(make_document(text))


def test_extract_metadata_empty_pages():
    document = make_document("")
    document = ExtractedDocument(
        document_id=document.document_id,
        filename=document.filename,
        department=document.department,
        source_path=document.source_path,
        page_count=0,
        pages=(),
    )

    with pytest.raises(ValueError, match="empty first page"):
        extract_document_metadata(document)


def test_extract_metadata_empty_first_page():
    document = make_document("   ")

    with pytest.raises(ValueError, match="empty first page"):
        extract_document_metadata(document)


def test_extract_metadata_case_insensitive_field_names():
    text = """document id FIN-001
version / status 2.1 / Approved
document owner Finance Director
effective date 01 January 2027
classification Internal
"""

    result = extract_document_metadata(make_document(text))

    assert result.document_id == "FIN-001"
    assert result.version == "2.1"
