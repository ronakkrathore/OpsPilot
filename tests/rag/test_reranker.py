
import pytest

from opspilot.rag.reranker import rerank_chunks
from opspilot.rag.retriever import RetrievedChunk


def make_chunk(chunk_id: str, text: str) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=chunk_id,
        document_id="doc-1",
        filename="test.pdf",
        department="finance",
        page_start=1,
        page_end=1,
        section_heading=None,
        text=text,
        similarity=0.8,
    )


class MockCrossEncoder:
    def __init__(self, scores):
        self.scores = scores
        self.received_pairs = None
        self.received_batch_size = None

    def predict(
        self,
        pairs,
        batch_size=32,
        show_progress_bar=False,
    ):
        self.received_pairs = pairs
        self.received_batch_size = batch_size
        return self.scores


def test_reranks_chunks_by_cross_encoder_score():
    chunks = [
        make_chunk("chunk-1", "General finance information"),
        make_chunk("chunk-2", "Invoice approval requirements"),
        make_chunk("chunk-3", "Supplier payment procedure"),
    ]

    model = MockCrossEncoder([0.2, 0.9, 0.6])

    result = rerank_chunks(
        question="What are the invoice approval requirements?",
        chunks=chunks,
        model=model,
    )

    assert [chunk.chunk_id for chunk in result] == [
        "chunk-2",
        "chunk-3",
        "chunk-1",
    ]


def test_reranker_preserves_original_chunk_objects():
    chunks = [
        make_chunk("chunk-1", "First chunk"),
        make_chunk("chunk-2", "Second chunk"),
    ]

    model = MockCrossEncoder([0.9, 0.5])

    result = rerank_chunks(
        question="Test question",
        chunks=chunks,
        model=model,
    )

    assert result[0] is chunks[0]
    assert result[1] is chunks[1]


def test_reranker_preserves_original_similarity_scores():
    chunks = [
        make_chunk("chunk-1", "First chunk"),
        make_chunk("chunk-2", "Second chunk"),
    ]

    model = MockCrossEncoder([0.3, 0.9])

    result = rerank_chunks(
        question="Test question",
        chunks=chunks,
        model=model,
    )

    assert result[0].similarity == 0.8
    assert result[1].similarity == 0.8


def test_reranker_returns_empty_list_for_no_chunks():
    model = MockCrossEncoder([])

    result = rerank_chunks(
        question="Test question",
        chunks=[],
        model=model,
    )

    assert result == []
    assert model.received_pairs is None


def test_reranker_rejects_empty_question():
    with pytest.raises(ValueError, match="Question cannot be empty"):
        rerank_chunks(
            question="   ",
            chunks=[make_chunk("chunk-1", "Test")],
            model=MockCrossEncoder([0.5]),
        )


def test_reranker_rejects_invalid_batch_size():
    with pytest.raises(ValueError, match="batch_size"):
        rerank_chunks(
            question="Test question",
            chunks=[make_chunk("chunk-1", "Test")],
            batch_size=0,
            model=MockCrossEncoder([0.5]),
        )


def test_reranker_rejects_mismatched_score_count():
    chunks = [
        make_chunk("chunk-1", "First chunk"),
        make_chunk("chunk-2", "Second chunk"),
    ]

    model = MockCrossEncoder([0.9])

    with pytest.raises(
        ValueError,
        match="unexpected number of scores",
    ):
        rerank_chunks(
            question="Test question",
            chunks=chunks,
            model=model,
        )


def test_reranker_passes_question_and_text_to_model():
    chunks = [
        make_chunk("chunk-1", "Invoice must be validated."),
        make_chunk("chunk-2", "Purchase orders require approval."),
    ]

    model = MockCrossEncoder([0.8, 0.6])

    rerank_chunks(
        question="What checks are required before payment?",
        chunks=chunks,
        batch_size=16,
        model=model,
    )

    assert model.received_pairs == [
        (
            "What checks are required before payment?",
            "Invoice must be validated.",
        ),
        (
            "What checks are required before payment?",
            "Purchase orders require approval.",
        ),
    ]
    assert model.received_batch_size == 16


def test_reranker_preserves_order_when_scores_are_equal():
    chunks = [
        make_chunk("chunk-1", "First chunk"),
        make_chunk("chunk-2", "Second chunk"),
    ]

    model = MockCrossEncoder([0.7, 0.7])

    result = rerank_chunks(
        question="Test question",
        chunks=chunks,
        model=model,
    )

    assert [chunk.chunk_id for chunk in result] == [
        "chunk-1",
        "chunk-2",
    ]
