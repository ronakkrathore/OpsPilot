
import re
from dataclasses import dataclass
from datetime import date, datetime

from opspilot.rag.pdf_extractor import ExtractedDocument


VALID_CLASSIFICATIONS = {
    "Public",
    "Internal",
    "Confidential",
    "Restricted",
}


@dataclass(frozen=True)
class DocumentMetadata:
    document_id: str
    department: str
    version: str
    status: str
    owner: str
    effective_date: date
    classification: str


def _extract_field(text: str, field: str) -> str | None:
    pattern = rf"^{re.escape(field)}\s+(.+?)\s*$"

    match = re.search(pattern, text, flags=re.MULTILINE | re.IGNORECASE)

    return match.group(1).strip() if match else None


def extract_document_metadata(
    document: ExtractedDocument,
) -> DocumentMetadata:
    """Extract and validate document-control metadata."""

    if not document.pages or not document.pages[0].strip():
        raise ValueError(
            f"{document.document_id}: Cannot extract metadata from an empty first page."
        )

    first_page = document.pages[0]

    document_id = (
        _extract_field(first_page, "Document ID")
        or document.document_id
    )

    combined = _extract_field(first_page, "Version / Status")

    if combined:
        parts = re.split(r"\s*/\s*", combined, maxsplit=1)

        version = parts[0].strip()
        status = parts[1].strip()
    else:
        version = _extract_field(first_page, "Version")
        status = _extract_field(first_page, "Status")

    owner = _extract_field(first_page, "Document Owner")
    effective_date_text = _extract_field(first_page, "Effective Date")
    classification = _extract_field(first_page, "Classification")

    required_fields = {
        "document_id": document_id,
        "version": version,
        "status": status,
        "owner": owner,
        "effective_date": effective_date_text,
        "classification": classification,
    }

    missing = [
        field for field, value in required_fields.items()
        if not value
    ]

    if missing:
        raise ValueError(
            f"{document.document_id}: Missing metadata fields: "
            f"{', '.join(missing)}"
        )

    if classification not in VALID_CLASSIFICATIONS:
        raise ValueError(
            f"{document.document_id}: Invalid classification "
            f"'{classification}'"
        )

    try:
        effective_date = datetime.strptime(
            effective_date_text,
            "%d %B %Y",
        ).date()
    except ValueError:
        try:
            effective_date = datetime.strptime(
                effective_date_text,
                "%d %b %Y",
            ).date()
        except ValueError as exc:
            raise ValueError(
                f"{document.document_id}: Invalid effective date "
                f"'{effective_date_text}'"
            ) from exc

    return DocumentMetadata(
        document_id=document_id,
        department=document.department,
        version=version,
        status=status,
        owner=owner,
        effective_date=effective_date,
        classification=classification,
    )
