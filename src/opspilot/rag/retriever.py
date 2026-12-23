
from dataclasses import dataclass

from opspilot.rag.database import get_rag_connection
from opspilot.rag.embeddings import EmbeddingModel


@dataclass(frozen=True)
class RetrievedChunk:
    chunk_id: str
    document_id: str
    filename: str
    department: str
    page_start: int
    page_end: int
    section_heading: str | None
    text: str
    similarity: float


def retrieve_chunks(
    question: str,
    embedding_model: EmbeddingModel | None = None,
    top_k: int = 5,
    candidate_pool_size: int | None = None,
) -> list[RetrievedChunk]:
    """Retrieve relevant chunks, optionally limiting chunks per document."""

    if not question.strip():
        raise ValueError("Question cannot be empty.")

    if top_k <= 0:
        raise ValueError("top_k must be greater than zero.")

    # Diversity parameters must either both be provided or both omitted.
    if (candidate_pool_size is None) :
        raise ValueError(
            "candidate_pool_size must be provided together."
        )

    diversified = candidate_pool_size is not None

    if diversified:
        if candidate_pool_size < top_k:
            raise ValueError("candidate_pool_size must be >= top_k.")


    if embedding_model is None:
        embedding_model = EmbeddingModel()

    query_embedding = embedding_model.embed_text(question)

    if len(query_embedding) != 384:
        raise ValueError("Query embedding must have 384 dimensions.")

    with get_rag_connection() as conn:
        with conn.cursor() as cur:

            if not diversified:
                # Original baseline retrieval: unchanged.
                cur.execute(
                    """
                    SELECT
                        c.chunk_id,
                        c.document_id,
                        d.filename,
                        d.department,
                        c.page_start,
                        c.page_end,
                        c.section_heading,
                        c.chunk_text,
                        1 - (c.embedding <=> %s::vector) AS similarity
                    FROM rag.document_chunks AS c
                    JOIN rag.documents AS d
                        ON c.document_id = d.document_id
                    ORDER BY c.embedding <=> %s::vector
                    LIMIT %s
                    """,
                    (
                        query_embedding,
                        query_embedding,
                        top_k,
                    ),
                )

            else:
                # Retrieve a larger candidate pool, then limit
                # how many chunks can come from each document.
                cur.execute(
                    """
                    WITH candidates AS (
                        SELECT
                            c.chunk_id,
                            c.document_id,
                            d.filename,
                            d.department,
                            c.page_start,
                            c.page_end,
                            c.section_heading,
                            c.chunk_text,
                            1 - (c.embedding <=> %s::vector) AS similarity
                        FROM rag.document_chunks AS c
                        JOIN rag.documents AS d
                            ON c.document_id = d.document_id
                        ORDER BY c.embedding <=> %s::vector
                        LIMIT %s
                    ),
                    ranked AS (
                        SELECT
                            *,
                            ROW_NUMBER() OVER (
                                PARTITION BY document_id
                                ORDER BY similarity DESC
                            ) AS document_rank
                        FROM candidates
                    )
                    SELECT
                        chunk_id,
                        document_id,
                        filename,
                        department,
                        page_start,
                        page_end,
                        section_heading,
                        chunk_text,
                        similarity
                    FROM ranked
                    WHERE document_rank <= %s
                    ORDER BY similarity DESC
                    LIMIT %s
                    """,
                    (
                        query_embedding,
                        query_embedding,
                        candidate_pool_size,
                        top_k,
                    ),
                )

            rows = cur.fetchall()

    return [
        RetrievedChunk(
            chunk_id=row[0],
            document_id=row[1],
            filename=row[2],
            department=row[3],
            page_start=row[4],
            page_end=row[5],
            section_heading=row[6],
            text=row[7],
            similarity=float(row[8]),
        )
        for row in rows
    ]



def retrieve_candidates(
    question: str,
    embedding_model: EmbeddingModel | None = None,
    candidate_pool_size: int = 30,
) -> list[RetrievedChunk]:
    """Retrieve vector-search candidates without document diversification."""

    if not question.strip():
        raise ValueError("Question cannot be empty.")

    if candidate_pool_size <= 0:
        raise ValueError("candidate_pool_size must be greater than zero.")

    if embedding_model is None:
        embedding_model = EmbeddingModel()

    query_embedding = embedding_model.embed_text(question)

    if len(query_embedding) != 384:
        raise ValueError("Query embedding must have 384 dimensions.")

    with get_rag_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT
                    c.chunk_id,
                    c.document_id,
                    d.filename,
                    d.department,
                    c.page_start,
                    c.page_end,
                    c.section_heading,
                    c.chunk_text,
                    1 - (c.embedding <=> %s::vector) AS similarity
                FROM rag.document_chunks AS c
                JOIN rag.documents AS d
                    ON c.document_id = d.document_id
                ORDER BY c.embedding <=> %s::vector
                LIMIT %s
                """,
                (
                    query_embedding,
                    query_embedding,
                    candidate_pool_size,
                ),
            )

            rows = cur.fetchall()

    return [
        RetrievedChunk(
            chunk_id=row[0],
            document_id=row[1],
            filename=row[2],
            department=row[3],
            page_start=row[4],
            page_end=row[5],
            section_heading=row[6],
            text=row[7],
            similarity=float(row[8]),
        )
        for row in rows
    ]


def retrieve_reranked_chunks(
    question: str,
    embedding_model: EmbeddingModel | None = None,
    top_k: int = 8,
    candidate_pool_size: int = 30,
) -> list[RetrievedChunk]:
    """Retrieve and rerank candidate chunks without document-level caps."""

    if not question.strip():
        raise ValueError("Question cannot be empty.")

    if top_k <= 0:
        raise ValueError("top_k must be greater than zero.")

    if candidate_pool_size < top_k:
        raise ValueError("candidate_pool_size must be >= top_k.")

    candidates = retrieve_candidates(
        question=question,
        embedding_model=embedding_model,
        candidate_pool_size=candidate_pool_size,
    )

    if not candidates:
        return []

    from opspilot.rag.reranker import rerank_chunks

    reranked = rerank_chunks(
        question=question,
        chunks=candidates,
    )

    return reranked[:top_k]
