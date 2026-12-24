
from collections.abc import Mapping, Sequence
from typing import Any
import re
import unicodedata

from opspilot.rag.retriever import RetrievedChunk


def _normalize_text(text: str) -> str:
    """Normalize text for reliable passage-to-chunk comparison."""

    text = unicodedata.normalize("NFKC", text)
    text = text.casefold()
    return re.sub(r"\s+", " ", text).strip()

def _validate_k_values(k_values: Sequence[int]) -> tuple[int, ...]:
    """Validate and normalize the requested retrieval cutoffs."""

    values = tuple(sorted(set(k_values)))

    if not values:
        raise ValueError("At least one K value is required.")

    if any(not isinstance(k, int) or isinstance(k, bool) or k <= 0 for k in values):
        raise ValueError("Every K value must be a positive integer.")

    return values


def _document_recall_at_k(
    expected_sources: set[str],
    retrieved_chunks: Sequence[RetrievedChunk],
    k: int,
) -> float:
    """Fraction of expected source documents found in the top K chunks."""

    retrieved_documents = {
        chunk.document_id for chunk in retrieved_chunks[:k]
    }

    return len(expected_sources & retrieved_documents) / len(expected_sources)


def _reciprocal_rank(
    expected_sources: set[str],
    retrieved_chunks: Sequence[RetrievedChunk],
) -> float:
    """Reciprocal rank of the first retrieved expected source document."""

    for rank, chunk in enumerate(retrieved_chunks, start=1):
        if chunk.document_id in expected_sources:
            return 1.0 / rank

    return 0.0


def _passage_coverage_at_k(
    supporting_passages: Sequence[dict[str, Any]],
    retrieved_chunks: Sequence[RetrievedChunk],
    k: int,
) -> float | None:
    """
    Fraction of supporting passages reached by the top K chunks.

    A passage is considered reached when a retrieved chunk belongs to the
    same document and its page range overlaps the passage's page range.

    This is page-level coverage, not exact text matching.
    """

    if not supporting_passages:
        return None

    retrieved = retrieved_chunks[:k]
    covered_passages = 0

    for passage in supporting_passages:
        passage_document = passage["document_id"]
        passage_start = passage["page_start"]
        passage_end = passage["page_end"]

        found = any(
            chunk.document_id == passage_document
            and chunk.page_start <= passage_end
            and chunk.page_end >= passage_start
            for chunk in retrieved
        )

        if found:
            covered_passages += 1

    return covered_passages / len(supporting_passages)


def _passage_recall_at_k(
    supporting_passages: Sequence[dict[str, Any]],
    retrieved_chunks: Sequence[RetrievedChunk],
    k: int,
) -> float | None:
    """
    Fraction of supporting passages whose complete text appears
    in a retrieved chunk from the same document.

    This is text-level evidence coverage, not page-level overlap.
    """

    if not supporting_passages:
        return None

    retrieved = retrieved_chunks[:k]
    matched_passages = 0

    

    for passage in supporting_passages:
        if (
            not isinstance(passage.get("text"), str)
            or not passage["text"].strip()
        ):
            raise ValueError(
                "Supporting passages must contain non-empty text."
            )

        passage_document = passage["document_id"]
        passage_text = _normalize_text(passage["text"])

        if not passage_text:
            continue

        found = any(
            chunk.document_id == passage_document
            and passage_text in _normalize_text(chunk.text)
            for chunk in retrieved
        )

        if found:
            matched_passages += 1

    return matched_passages / len(supporting_passages)


def evaluate_retrieval(
    evaluation_questions: Sequence[dict[str, Any]],
    retrieved_by_question: Mapping[str, Sequence[RetrievedChunk]],
    k_values: Sequence[int] = (1, 3, 5),
) -> dict[str, Any]:
    """
    Calculate retrieval metrics for answerable questions.

    Unanswerable questions are reported separately as diagnostics.
    Metrics are macro-averaged across questions.
    """

    ks = _validate_k_values(k_values)

    answerable_questions = [
        question
        for question in evaluation_questions
        if question["answerable"]
    ]

    unanswerable_questions = [
        question
        for question in evaluation_questions
        if not question["answerable"]
    ]

    if not answerable_questions:
        raise ValueError("Evaluation dataset has no answerable questions.")

   

    metrics: dict[str, dict[str, float | None]] = {}

    for k in ks:
        recalls = []
        hits = []
        passage_coverages = []
        passage_recalls = []

        for question in answerable_questions:
            question_id = question["id"]
            expected_sources = set(question["expected_sources"])

            if not expected_sources:
                raise ValueError(
                    f"{question_id} is answerable but has no expected sources."
                )

            answerable_ids = {
                    question["id"]
                    for question in answerable_questions
                }
            
            missing_ids = answerable_ids - set(retrieved_by_question)
            
            if missing_ids:
                    raise ValueError(
                        f"Missing retrieval results for questions: {sorted(missing_ids)}"
                    )

            retrieved_chunks = retrieved_by_question.get(question_id, [])

            recall = _document_recall_at_k(
                expected_sources,
                retrieved_chunks,
                k,
            )
            recalls.append(recall)
            hits.append(float(recall > 0))

            passage_coverage = _passage_coverage_at_k(
                question["supporting_passages"],
                retrieved_chunks,
                k,
            )

            passage_recall = _passage_recall_at_k(
                question["supporting_passages"],
                retrieved_chunks,
                k,
            )

            if passage_recall is not None:
                passage_recalls.append(passage_recall)

            if passage_coverage is not None:
                passage_coverages.append(passage_coverage)

        metrics[f"@{k}"] = {
            "document_recall": sum(recalls) / len(recalls),
            "hit_rate": sum(hits) / len(hits),
            "page_coverage": (
                sum(passage_coverages) / len(passage_coverages)
                if passage_coverages
                else None
            ),
            "passage_recall": (
                sum(passage_recalls) / len(passage_recalls)
                if passage_recalls
                else None
            ),
        }

    reciprocal_ranks = []

    for question in answerable_questions:
        question_id = question["id"]
        expected_sources = set(question["expected_sources"])
        retrieved_chunks = retrieved_by_question.get(question_id, [])

        reciprocal_ranks.append(
            _reciprocal_rank(expected_sources, retrieved_chunks)
        )

    unanswerable_diagnostics = []

    for question in unanswerable_questions:
        retrieved_chunks = retrieved_by_question.get(question["id"], [])

        unanswerable_diagnostics.append(
            {
                "id": question["id"],
                "question": question["question"],
                "retrieved_documents": [
                    chunk.document_id for chunk in retrieved_chunks
                ],
                "top_similarity": (
                    retrieved_chunks[0].similarity
                    if retrieved_chunks
                    else None
                ),
            }
        )

    return {
        "answerable_questions": len(answerable_questions),
        "unanswerable_questions": len(unanswerable_questions),
        "metrics": metrics,
        "mrr": sum(reciprocal_ranks) / len(reciprocal_ranks),
        "unanswerable_diagnostics": unanswerable_diagnostics,
    }
