from functools import lru_cache
from sentence_transformers import CrossEncoder
from opspilot.rag.retriever import RetrievedChunk


MODEL_NAME = "cross-encoder/ms-marco-MiniLM-L-6-v2"


@lru_cache(maxsize=1)
def _load_reranker() -> CrossEncoder:
    """Load and cache the cross-encoder model on CPU."""
    return CrossEncoder(
        MODEL_NAME,
        device="cpu",
    )


def rerank_chunks(
    question: str,
    chunks: list[RetrievedChunk],
    batch_size: int = 32,
    model: CrossEncoder | None = None,
) -> list[RetrievedChunk]:
    """Rerank retrieved chunks using cross-encoder relevance scores."""

    if not question.strip():
        raise ValueError("Question cannot be empty.")

    if batch_size <= 0:
        raise ValueError("batch_size must be greater than zero.")

    if not chunks:
        return []

    if model is None:
        model = _load_reranker()

    pairs = [
        (question, chunk.text)
        for chunk in chunks
    ]

    scores = model.predict(
        pairs,
        batch_size=batch_size,
        show_progress_bar=False,
    )

    if len(scores) != len(chunks):
        raise ValueError(
            "Reranker returned an unexpected number of scores."
        )

    # Python's sort is stable, preserving original order for ties.
    ranked = sorted(
        zip(scores, chunks),
        key=lambda item: float(item[0]),
        reverse=True,
    )

    return [
        chunk
        for _, chunk in ranked
    ]
