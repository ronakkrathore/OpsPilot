from dataclasses import dataclass
from pathlib import Path

from opspilot.rag.chunker import DocumentChunk, chunk_documents
from opspilot.rag.database import get_rag_connection
from opspilot.rag.embeddings import EmbeddingModel
from opspilot.rag.metadata_extractor import (
    DocumentMetadata,
    extract_document_metadata,
)
from opspilot.rag.pdf_extractor import (
    ExtractedDocument,
    extract_knowledge_base,
)

@dataclass(frozen=True)
class IngestionReport:
    documents_processed: int
    chunks_created: int
    embeddings_created: int

@dataclass(frozen=True)
class PreparedIngestion:
    documents: list[ExtractedDocument]
    metadata_by_id: dict[str, DocumentMetadata]
    chunks: list[DocumentChunk]
    embeddings: list[list[float]]

    @property
    def report(self) -> IngestionReport:
        return IngestionReport(
            documents_processed=len(self.documents),
            chunks_created=len(self.chunks),
            embeddings_created=len(self.embeddings),
        )

def prepare_knowledge_base(
    knowledge_base_path: Path,
    embedding_model: EmbeddingModel | None = None,
    batch_size: int = 64,
    max_chars: int = 1200,
    overlap_chars: int = 150,
) -> PreparedIngestion:
    """Extract, validate, chunk, and embed a knowledge base."""

    if batch_size <= 0:
        raise ValueError("batch_size must be greater than zero")

    knowledge_base_path = Path(knowledge_base_path)

    if not knowledge_base_path.is_dir():
        raise FileNotFoundError(
            f"Knowledge base directory not found: {knowledge_base_path}"
        )

    # 1. Extract PDFs.
    documents = extract_knowledge_base(knowledge_base_path)

    if not documents:
        raise ValueError("No PDF documents found in the knowledge base.")

    # 2. Extract and validate metadata.
    metadata_by_id = {
        document.document_id: extract_document_metadata(document)
        for document in documents
    }

    for document in documents:
        metadata = metadata_by_id[document.document_id]

        if metadata.document_id != document.document_id:
            raise ValueError(
                f"Document ID mismatch for {document.filename}: "
                f"{metadata.document_id} != {document.document_id}"
            )

    # 3. Generate chunks.
    chunks = chunk_documents(
        documents,
        max_chars=max_chars,
        overlap_chars=overlap_chars,
    )

    if not chunks:
        raise ValueError("Knowledge base produced no chunks.")

    chunked_document_ids = {chunk.document_id for chunk in chunks}

    missing_documents = {
        document.document_id
        for document in documents
        if document.document_id not in chunked_document_ids
    }

    if missing_documents:
        raise ValueError(
            f"Documents produced no chunks: {sorted(missing_documents)}"
        )

    # 4. Generate embeddings.
    if embedding_model is None:
        embedding_model = EmbeddingModel()

    embeddings = []

    for start in range(0, len(chunks), batch_size):
        batch = chunks[start : start + batch_size]

        batch_embeddings = embedding_model.embed_texts(
            [chunk.text for chunk in batch]
        )

        if len(batch_embeddings) != len(batch):
            raise ValueError(
                "Embedding count does not match the batch size."
            )

        if any(len(vector) != 384 for vector in batch_embeddings):
            raise ValueError("An embedding has an unexpected dimension.")

        embeddings.extend(batch_embeddings)

    return PreparedIngestion(
        documents=documents,
        metadata_by_id=metadata_by_id,
        chunks=chunks,
        embeddings=embeddings,
    )


def ingest_knowledge_base(
    knowledge_base_path: Path,
    embedding_model: EmbeddingModel | None = None,
    batch_size: int = 64,
    max_chars: int = 1200,
    overlap_chars: int = 150,
) -> IngestionReport:
    """Prepare and store a knowledge base in PostgreSQL."""

    prepared = prepare_knowledge_base(
        knowledge_base_path=knowledge_base_path,
        embedding_model=embedding_model,
        batch_size=batch_size,
        max_chars=max_chars,
        overlap_chars=overlap_chars,
    )

    # Store everything in one database transaction.
    with get_rag_connection() as conn:
        with conn.cursor() as cur:

            for document in prepared.documents:
                metadata = prepared.metadata_by_id[document.document_id]

                cur.execute(
                    """
                    INSERT INTO rag.documents (
                        document_id,
                        filename,
                        department,
                        source_path,
                        version,
                        status,
                        classification,
                        owner,
                        effective_date,
                        page_count
                    )
                    VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                    ON CONFLICT (document_id)
                    DO UPDATE SET
                        filename = EXCLUDED.filename,
                        department = EXCLUDED.department,
                        source_path = EXCLUDED.source_path,
                        version = EXCLUDED.version,
                        status = EXCLUDED.status,
                        classification = EXCLUDED.classification,
                        owner = EXCLUDED.owner,
                        effective_date = EXCLUDED.effective_date,
                        page_count = EXCLUDED.page_count,
                        updated_at = NOW()
                    """,
                    (
                        metadata.document_id,
                        document.filename,
                        metadata.department,
                        document.source_path,
                        metadata.version,
                        metadata.status,
                        metadata.classification,
                        metadata.owner,
                        metadata.effective_date,
                        document.page_count,
                    ),
                )

                # Replace existing chunks for this document.
                cur.execute(
                    """
                    DELETE FROM rag.document_chunks
                    WHERE document_id = %s
                    """,
                    (metadata.document_id,),
                )

            # Insert all newly generated chunks.
            chunk_rows = [
                (
                    chunk.chunk_id,
                    chunk.document_id,
                    chunk.chunk_index,
                    chunk.page_start,
                    chunk.page_end,
                    chunk.section_heading,
                    chunk.text,
                    embedding,
                )
                for chunk, embedding in zip(
                    prepared.chunks,
                    prepared.embeddings,
                )
            ]

            cur.executemany(
                """
                INSERT INTO rag.document_chunks (
                    chunk_id,
                    document_id,
                    chunk_index,
                    page_start,
                    page_end,
                    section_heading,
                    chunk_text,
                    embedding
                )
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
                """,
                chunk_rows,
            )

    return prepared.report