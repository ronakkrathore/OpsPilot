
from dataclasses import dataclass
from pathlib import Path

from pypdf import PdfReader



@dataclass(frozen=True)
class ExtractedDocument:
    document_id: str
    filename: str
    department: str
    source_path: str
    page_count: int
    pages: tuple[str, ...]

    @property
    def text(self) -> str:
        return "\n\n".join(
            page for page in self.pages if page
        ).strip()

class PDFExtractionError(Exception):
    """Raised when a PDF cannot be extracted."""

def extract_pdf(pdf_path: Path) -> ExtractedDocument:
    """
    Extract text and basic metadata from a single knowledge-base PDF.

    Expected filename format:
        DOCUMENT-ID_descriptive-name.pdf

    Expected directory structure:
        knowledge_base/<department>/<filename>.pdf
    """
    pdf_path = Path(pdf_path)

    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF not found: {pdf_path}")

    if pdf_path.suffix.lower() != ".pdf":
        raise ValueError(f"Expected a PDF file: {pdf_path}")

    try:
        reader = PdfReader(str(pdf_path))

        if reader.is_encrypted:
            raise PDFExtractionError(
                f"Encrypted PDF is not supported: {pdf_path.name}"
            )

        page_texts = [
            (page.extract_text() or "").strip()
            for page in reader.pages
        ]

        text = "\n\n".join(
            page_text for page_text in page_texts if page_text
        ).strip()

        if not text:
            raise PDFExtractionError(
                f"No extractable text found: {pdf_path.name}"
            )

        document_id = pdf_path.stem.split("_", maxsplit=1)[0]

        if not document_id:
            raise PDFExtractionError(
                f"Could not determine document ID: {pdf_path.name}"
            )

        department = pdf_path.parent.name

        
        return ExtractedDocument(
            document_id=document_id,
            filename=pdf_path.name,
            department=department,
            source_path=str(pdf_path),
            page_count=len(reader.pages),
            pages=tuple(page_texts),
        )


    except PDFExtractionError:
        raise

    except Exception as exc:
        raise PDFExtractionError(
            f"Failed to extract {pdf_path.name}: {exc}"
        ) from exc


def extract_knowledge_base(
    knowledge_base_path: Path,
) -> list[ExtractedDocument]:
    """
    Extract all PDFs recursively from the knowledge-base directory.
    """
    knowledge_base_path = Path(knowledge_base_path)

    if not knowledge_base_path.exists():
        raise FileNotFoundError(
            f"Knowledge base directory not found: {knowledge_base_path}"
        )

    pdf_paths = sorted(knowledge_base_path.rglob("*.pdf"))

    if not pdf_paths:
        raise ValueError(
            f"No PDF documents found in: {knowledge_base_path}"
        )

    documents = []

    for pdf_path in pdf_paths:
        documents.append(extract_pdf(pdf_path))

    return documents
