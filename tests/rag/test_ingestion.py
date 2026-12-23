
from datetime import date
from unittest.mock import MagicMock, call, patch

import pytest

from opspilot.rag.ingestion import (
    IngestionReport,
    ingest_knowledge_base,
)


@pytest.fixture
def fake_document():
    return MagicMock(
        document_id="FIN-GOV-001",
        filename="FIN-GOV-001.pdf",
        department="finance",
        source_path="/knowledge_base/finance/FIN-GOV-001.pdf",
        page_count=5,
        pages=("Example document content.",),
    )


@pytest.fixture
def fake_metadata():
    return MagicMock(
        document_id="FIN-GOV-001",
        department="finance",
        version="1.0",
        status="Approved",
        owner="CFO",
        effective_date=date(2026, 1, 1),
        classification="Internal",
    )


@pytest.fixture
def fake_chunk():
    return MagicMock(
        chunk_id="FIN-GOV-001-P001-C0000",
        document_id="FIN-GOV-001",
        chunk_index=0,
        page_start=1,
        page_end=1,
        section_heading="Financial Governance",
        text="Purchase orders require appropriate approval.",
    )


def test_ingestion_rejects_missing_knowledge_base(tmp_path):
    with pytest.raises(FileNotFoundError):
        ingest_knowledge_base(tmp_path / "missing")


def test_ingestion_rejects_invalid_batch_size(tmp_path):
    with pytest.raises(ValueError, match="batch_size"):
        ingest_knowledge_base(tmp_path, batch_size=0)


@patch("opspilot.rag.ingestion.get_rag_connection")
@patch("opspilot.rag.ingestion.extract_knowledge_base")
@patch("opspilot.rag.ingestion.extract_document_metadata")
@patch("opspilot.rag.ingestion.chunk_documents")
def test_ingestion_processes_documents(
    mock_chunk_documents,
    mock_extract_metadata,
    mock_extract_documents,
    mock_get_connection,
    tmp_path,
    fake_document,
    fake_metadata,
    fake_chunk,
):
    mock_extract_documents.return_value = [fake_document]
    mock_extract_metadata.return_value = fake_metadata
    mock_chunk_documents.return_value = [fake_chunk]

    fake_embedding_model = MagicMock()
    fake_embedding_model.embed_texts.return_value = [[0.1] * 384]

    mock_connection = MagicMock()
    mock_cursor = MagicMock()

    mock_connection.__enter__.return_value = mock_connection
    mock_connection.cursor.return_value.__enter__.return_value = mock_cursor

    mock_get_connection.return_value = mock_connection

    report = ingest_knowledge_base(
        tmp_path,
        embedding_model=fake_embedding_model,
    )

    assert report == IngestionReport(
        documents_processed=1,
        chunks_created=1,
        embeddings_created=1,
    )

    mock_extract_documents.assert_called_once()
    mock_extract_metadata.assert_called_once_with(fake_document)
    mock_chunk_documents.assert_called_once()
    fake_embedding_model.embed_texts.assert_called_once_with(
        [fake_chunk.text]
    )

    assert mock_cursor.execute.call_count == 2
    mock_cursor.executemany.assert_called_once()


@patch("opspilot.rag.ingestion.extract_knowledge_base")
def test_ingestion_rejects_empty_knowledge_base(
    mock_extract_documents,
    tmp_path,
):
    mock_extract_documents.return_value = []

    with pytest.raises(ValueError, match="No PDF documents"):
        ingest_knowledge_base(tmp_path)


@patch("opspilot.rag.ingestion.extract_knowledge_base")
@patch("opspilot.rag.ingestion.extract_document_metadata")
@patch("opspilot.rag.ingestion.chunk_documents")
def test_ingestion_rejects_document_without_chunks(
    mock_chunk_documents,
    mock_extract_metadata,
    mock_extract_documents,
    tmp_path,
    fake_document,
    fake_metadata,
):
    mock_extract_documents.return_value = [fake_document]
    mock_extract_metadata.return_value = fake_metadata
    mock_chunk_documents.return_value = []

    fake_embedding_model = MagicMock()

    with pytest.raises(ValueError, match="no chunks"):
        ingest_knowledge_base(
            tmp_path,
            embedding_model=fake_embedding_model,
        )

    fake_embedding_model.embed_texts.assert_not_called()


@patch("opspilot.rag.ingestion.extract_knowledge_base")
@patch("opspilot.rag.ingestion.extract_document_metadata")
@patch("opspilot.rag.ingestion.chunk_documents")
def test_ingestion_rejects_document_id_mismatch(
    mock_chunk_documents,
    mock_extract_metadata,
    mock_extract_documents,
    tmp_path,
    fake_document,
):
    mock_extract_documents.return_value = [fake_document]

    mock_extract_metadata.return_value = MagicMock(
        document_id="DIFFERENT-ID"
    )

    with pytest.raises(ValueError, match="Document ID mismatch"):
        ingest_knowledge_base(
            tmp_path,
            embedding_model=MagicMock(),
        )

    mock_chunk_documents.assert_not_called()


@patch("opspilot.rag.ingestion.extract_knowledge_base")
@patch("opspilot.rag.ingestion.extract_document_metadata")
@patch("opspilot.rag.ingestion.chunk_documents")
def test_ingestion_rejects_invalid_embedding_dimension(
    mock_chunk_documents,
    mock_extract_metadata,
    mock_extract_documents,
    tmp_path,
    fake_document,
    fake_metadata,
    fake_chunk,
):
    mock_extract_documents.return_value = [fake_document]
    mock_extract_metadata.return_value = fake_metadata
    mock_chunk_documents.return_value = [fake_chunk]

    fake_embedding_model = MagicMock()
    fake_embedding_model.embed_texts.return_value = [[0.1] * 100]

    with pytest.raises(ValueError, match="dimension"):
        ingest_knowledge_base(
            tmp_path,
            embedding_model=fake_embedding_model,
        )


def test_ingestion_report_fields():
    report = IngestionReport(
        documents_processed=22,
        chunks_created=780,
        embeddings_created=780,
    )

    assert report.documents_processed == 22
    assert report.chunks_created == 780
    assert report.embeddings_created == 780
