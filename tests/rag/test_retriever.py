from unittest.mock import MagicMock, patch

import pytest

from opspilot.rag.retriever import (
    RetrievedChunk,
    retrieve_candidates,
    retrieve_reranked_chunks,
    retrieve_chunks
)


@pytest.fixture
def fake_embedding_model():
    model = MagicMock()
    model.embed_text.return_value = [0.1] * 384
    return model


@pytest.fixture
def fake_database_row():
    return (
        "CS-POL-001-P001-C0000",
        "CS-POL-001",
        "CS-POL-001.pdf",
        "customer_support",
        1,
        2,
        "Customer Support Policy",
        "Customer complaints must be handled according to policy.",
        0.92,
    )


def test_retriever_rejects_empty_question():
    with pytest.raises(ValueError, match="empty"):
        retrieve_candidates("   ")





def test_retriever_rejects_wrong_embedding_dimension(
    fake_embedding_model,
):
    fake_embedding_model.embed_text.return_value = [0.1] * 100

    with pytest.raises(ValueError, match="384"):
        retrieve_candidates(
            "How are refunds handled?",
            embedding_model=fake_embedding_model,
        )


@patch("opspilot.rag.retriever.get_rag_connection")
def test_retriever_returns_matching_chunks(
    mock_connection,
    fake_embedding_model,
    fake_database_row,
):
    mock_conn = MagicMock()
    mock_cursor = MagicMock()

    mock_connection.return_value.__enter__.return_value = mock_conn
    mock_conn.cursor.return_value.__enter__.return_value = mock_cursor

    mock_cursor.fetchall.return_value = [fake_database_row]

    results = retrieve_candidates(
        "How are refunds handled?",
        embedding_model=fake_embedding_model,
    )

    assert len(results) == 1
    assert isinstance(results[0], RetrievedChunk)

    result = results[0]

    assert result.document_id == "CS-POL-001"
    assert result.department == "customer_support"
    assert result.similarity == pytest.approx(0.92)


@patch("opspilot.rag.retriever.get_rag_connection")
def test_retrieve_candidates_passes_pool_size_to_database(
    mock_connection,
    fake_embedding_model,
):
    mock_conn = MagicMock()
    mock_cursor = MagicMock()

    mock_connection.return_value.__enter__.return_value = mock_conn
    mock_conn.cursor.return_value.__enter__.return_value = mock_cursor
    mock_cursor.fetchall.return_value = []

    retrieve_candidates(
        "How are refunds handled?",
        embedding_model=fake_embedding_model,
        candidate_pool_size=3,
    )

    query_args = mock_cursor.execute.call_args.args
    assert query_args[1][2] == 3




@patch("opspilot.rag.retriever.get_rag_connection")
def test_retrieve_candidates_returns_empty_list_when_no_matches(
    mock_connection,
    fake_embedding_model,
):
    mock_conn = MagicMock()
    mock_cursor = MagicMock()

    mock_connection.return_value.__enter__.return_value = mock_conn
    mock_conn.cursor.return_value.__enter__.return_value = mock_cursor
    mock_cursor.fetchall.return_value = []

    results = retrieve_candidates(
        "Unknown question",
        embedding_model=fake_embedding_model,
    )

    assert results == []


def test_retriever_validates_question_before_loading_model():
    with patch("opspilot.rag.retriever.EmbeddingModel") as mock_model:
        with pytest.raises(ValueError):
            retrieve_candidates("")

        mock_model.assert_not_called()


def test_retrieve_candidates_rejects_empty_question():
    with pytest.raises(ValueError, match="empty"):
        retrieve_candidates("   ")


def test_retrieve_candidates_rejects_invalid_pool_size():
    with pytest.raises(ValueError, match="candidate_pool_size"):
        retrieve_candidates(
            "How are refunds handled?",
            candidate_pool_size=0,
        )


def test_retrieve_candidates_rejects_wrong_embedding_dimension(
    fake_embedding_model,
):
    fake_embedding_model.embed_text.return_value = [0.1] * 100

    with pytest.raises(ValueError, match="384"):
        retrieve_candidates(
            "How are refunds handled?",
            embedding_model=fake_embedding_model,
        )


@patch("opspilot.rag.retriever.get_rag_connection")
def test_retrieve_candidates_returns_matching_chunks(
    mock_connection,
    fake_embedding_model,
    fake_database_row,
):
    mock_conn = MagicMock()
    mock_cursor = MagicMock()

    mock_connection.return_value.__enter__.return_value = mock_conn
    mock_conn.cursor.return_value.__enter__.return_value = mock_cursor

    mock_cursor.fetchall.return_value = [fake_database_row]

    results = retrieve_candidates(
        "How are refunds handled?",
        embedding_model=fake_embedding_model,
    )

    assert len(results) == 1
    assert isinstance(results[0], RetrievedChunk)
    assert results[0].chunk_id == "CS-POL-001-P001-C0000"
    assert results[0].document_id == "CS-POL-001"
    assert results[0].similarity == pytest.approx(0.92)


@patch("opspilot.rag.retriever.get_rag_connection")
def test_retrieve_candidates_passes_pool_size_to_database(
    mock_connection,
    fake_embedding_model,
):
    mock_conn = MagicMock()
    mock_cursor = MagicMock()

    mock_connection.return_value.__enter__.return_value = mock_conn
    mock_conn.cursor.return_value.__enter__.return_value = mock_cursor

    mock_cursor.fetchall.return_value = []

    retrieve_candidates(
        "How are refunds handled?",
        embedding_model=fake_embedding_model,
        candidate_pool_size=30,
    )

    query_args = mock_cursor.execute.call_args.args

    assert query_args[1][2] == 30


@patch("opspilot.rag.retriever.get_rag_connection")
def test_retrieve_candidates_returns_empty_list_when_no_matches(
    mock_connection,
    fake_embedding_model,
):
    mock_conn = MagicMock()
    mock_cursor = MagicMock()

    mock_connection.return_value.__enter__.return_value = mock_conn
    mock_conn.cursor.return_value.__enter__.return_value = mock_cursor

    mock_cursor.fetchall.return_value = []

    results = retrieve_candidates(
        "Unknown question",
        embedding_model=fake_embedding_model,
    )

    assert results == []


def test_retrieve_candidates_validates_question_before_loading_model():
    with patch("opspilot.rag.retriever.EmbeddingModel") as mock_model:
        with pytest.raises(ValueError):
            retrieve_candidates("")

        mock_model.assert_not_called()


@patch("opspilot.rag.retriever.retrieve_candidates")
@patch("opspilot.rag.reranker.rerank_chunks")
def test_reranked_retrieval_returns_top_k(
    mock_rerank,
    mock_candidates,
):
    chunks = [
        RetrievedChunk(
            chunk_id=f"chunk-{i}",
            document_id=f"doc-{i}",
            filename=f"doc-{i}.pdf",
            department="finance",
            page_start=1,
            page_end=1,
            section_heading=None,
            text=f"Chunk {i}",
            similarity=0.8,
        )
        for i in range(5)
    ]

    mock_candidates.return_value = chunks
    mock_rerank.return_value = chunks

    results = retrieve_reranked_chunks(
        "Test question",
        top_k=3,
        candidate_pool_size=5,
    )

    assert len(results) == 3
    assert [chunk.chunk_id for chunk in results] == [
        "chunk-0",
        "chunk-1",
        "chunk-2",
    ]


@patch("opspilot.rag.retriever.retrieve_candidates")
@patch("opspilot.rag.reranker.rerank_chunks")
def test_reranked_retrieval_does_not_limit_chunks_per_document(
    mock_rerank,
    mock_candidates,
):
    chunks = [
        RetrievedChunk(
            chunk_id=f"chunk-{i}",
            document_id=document_id,
            filename=f"{document_id}.pdf",
            department="finance",
            page_start=1,
            page_end=1,
            section_heading=None,
            text=f"Chunk {i}",
            similarity=0.8,
        )
        for i, document_id in enumerate(
            ["doc-1", "doc-1", "doc-1", "doc-2", "doc-3"]
        )
    ]

    mock_candidates.return_value = chunks
    mock_rerank.return_value = chunks

    results = retrieve_reranked_chunks(
        "Test question",
        top_k=5,
        candidate_pool_size=5,
    )

    document_ids = [chunk.document_id for chunk in results]

    assert document_ids == [
        "doc-1",
        "doc-1",
        "doc-1",
        "doc-2",
        "doc-3",
    ]


@patch("opspilot.rag.retriever.retrieve_candidates")
@patch("opspilot.rag.reranker.rerank_chunks")
def test_reranked_retrieval_returns_empty_when_no_candidates(
    mock_rerank,
    mock_candidates,
):
    mock_candidates.return_value = []

    results = retrieve_reranked_chunks("Test question")

    assert results == []
    mock_rerank.assert_not_called()


def test_reranked_retrieval_rejects_invalid_parameters():
    with pytest.raises(ValueError, match="top_k"):
        retrieve_reranked_chunks("Test", top_k=0)

    with pytest.raises(ValueError, match="candidate_pool_size"):
        retrieve_reranked_chunks(
            "Test",
            top_k=5,
            candidate_pool_size=3,
        )


@patch("opspilot.rag.retriever.get_rag_connection")
def test_retrieve_chunks_baseline_retrieval(
    mock_connection,
    fake_embedding_model,
    fake_database_row,
):
    mock_conn = MagicMock()
    mock_cursor = MagicMock()
    mock_connection.return_value.__enter__.return_value = mock_conn
    mock_conn.cursor.return_value.__enter__.return_value = mock_cursor
    mock_cursor.fetchall.return_value = [fake_database_row]

    results = retrieve_chunks(
        "How are refunds handled?",
        embedding_model=fake_embedding_model,
        top_k=5,
    )

    assert len(results) == 1
    assert results[0].chunk_id == "CS-POL-001-P001-C0000"
    assert results[0].similarity == pytest.approx(0.92)

    query = mock_cursor.execute.call_args.args[0]
    params = mock_cursor.execute.call_args.args[1]

    assert "ORDER BY c.embedding <=>" in query
    assert "ROW_NUMBER()" not in query
    assert params[2] == 5


@patch("opspilot.rag.retriever.get_rag_connection")
def test_retrieve_chunks_diversified_retrieval(
    mock_connection,
    fake_embedding_model,
    fake_database_row,
):
    mock_conn = MagicMock()
    mock_cursor = MagicMock()
    mock_connection.return_value.__enter__.return_value = mock_conn
    mock_conn.cursor.return_value.__enter__.return_value = mock_cursor
    mock_cursor.fetchall.return_value = [fake_database_row]

    results = retrieve_chunks(
        "How are refunds handled?",
        embedding_model=fake_embedding_model,
        top_k=5,
        candidate_pool_size=30,
    )

    assert len(results) == 1

    query = mock_cursor.execute.call_args.args[0]
    params = mock_cursor.execute.call_args.args[1]

    assert "ROW_NUMBER()" in query
    assert "PARTITION BY document_id" in query
    assert params == (
        [0.1] * 384,
        [0.1] * 384,
        30,
        5,
    )


def test_retrieve_chunks_rejects_empty_question():
    with pytest.raises(ValueError, match="empty"):
        retrieve_chunks("   ")


def test_retrieve_chunks_rejects_invalid_top_k():
    with pytest.raises(ValueError, match="top_k"):
        retrieve_chunks("Test question", top_k=0)


def test_retrieve_chunks_rejects_candidate_pool_smaller_than_top_k():
    with pytest.raises(ValueError, match="candidate_pool_size"):
        retrieve_chunks(
            "Test question",
            top_k=5,
            candidate_pool_size=3,
        )


def test_retrieve_chunks_rejects_wrong_embedding_dimension(
    fake_embedding_model,
):
    fake_embedding_model.embed_text.return_value = [0.1] * 100

    with pytest.raises(ValueError, match="384"):
        retrieve_chunks(
            "Test question",
            embedding_model=fake_embedding_model,
        )


@patch("opspilot.rag.retriever.get_rag_connection")
def test_retrieve_chunks_returns_empty_when_no_matches(
    mock_connection,
    fake_embedding_model,
):
    mock_conn = MagicMock()
    mock_cursor = MagicMock()
    mock_connection.return_value.__enter__.return_value = mock_conn
    mock_conn.cursor.return_value.__enter__.return_value = mock_cursor
    mock_cursor.fetchall.return_value = []

    results = retrieve_chunks(
        "Unknown question",
        embedding_model=fake_embedding_model,
    )

    assert results == []


@patch("opspilot.rag.retriever.EmbeddingModel")
@patch("opspilot.rag.retriever.get_rag_connection")
def test_retrieve_chunks_creates_default_embedding_model(
    mock_connection,
    mock_embedding_class,
    fake_database_row,
):
    mock_conn = MagicMock()
    mock_cursor = MagicMock()
    mock_connection.return_value.__enter__.return_value = mock_conn
    mock_conn.cursor.return_value.__enter__.return_value = mock_cursor
    mock_cursor.fetchall.return_value = [fake_database_row]

    model = mock_embedding_class.return_value
    model.embed_text.return_value = [0.1] * 384

    results = retrieve_chunks("Test question")

    mock_embedding_class.assert_called_once()
    model.embed_text.assert_called_once_with("Test question")
    assert len(results) == 1


@patch("opspilot.rag.retriever.get_rag_connection")
def test_retrieve_chunks_maps_all_database_fields(
    mock_connection,
    fake_embedding_model,
):
    mock_conn = MagicMock()
    mock_cursor = MagicMock()
    mock_connection.return_value.__enter__.return_value = mock_conn
    mock_conn.cursor.return_value.__enter__.return_value = mock_cursor

    mock_cursor.fetchall.return_value = [
        (
            "chunk-1",
            "doc-1",
            "policy.pdf",
            "finance",
            3,
            4,
            None,
            "Policy content",
            0.876,
        )
    ]

    result = retrieve_chunks(
        "Test question",
        embedding_model=fake_embedding_model,
    )[0]

    assert result == RetrievedChunk(
        chunk_id="chunk-1",
        document_id="doc-1",
        filename="policy.pdf",
        department="finance",
        page_start=3,
        page_end=4,
        section_heading=None,
        text="Policy content",
        similarity=pytest.approx(0.876),
    )
