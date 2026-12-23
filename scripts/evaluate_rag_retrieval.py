
import json
from pathlib import Path

from opspilot.rag.embeddings import EmbeddingModel
from opspilot.rag.evaluation import evaluate_retrieval
from opspilot.rag.retriever import retrieve_reranked_chunks


PROJECT_ROOT = Path(__file__).resolve().parents[1]

EVALUATION_PATH = (
    PROJECT_ROOT
    / "data"
    / "evaluation"
    / "rag"
    / "rag_evaluation.json"
)

K_VALUES = (5, 8, 10)
CANDIDATE_POOL_SIZE = 30


def load_evaluation_questions() -> list[dict]:
    """Load the RAG evaluation dataset."""

    with EVALUATION_PATH.open(encoding="utf-8") as file:
        questions = json.load(file)

    if not isinstance(questions, list):
        raise ValueError("RAG evaluation dataset must be a JSON list.")

    return questions


def main() -> None:
    questions = load_evaluation_questions()

    if not questions:
        raise ValueError("RAG evaluation dataset is empty.")

    print("=" * 65)
    print("OPSPILOT — RAG RETRIEVAL TOP-K BENCHMARK")
    print("=" * 65)
    print(f"Evaluation questions : {len(questions)}")
    print(f"Candidate pool       : {CANDIDATE_POOL_SIZE}")
    print(f"Final top-k values   : {K_VALUES}")
    print()

    # Load the embedding model once.
    embedding_model = EmbeddingModel()

    # Retrieve the maximum required number of chunks once per question.
    # The same ranked results are evaluated at each k value.
    retrieved_by_question = {}

    for question in questions:
        question_id = question["id"]

        retrieved_chunks = retrieve_reranked_chunks(
            question=question["question"],
            embedding_model=embedding_model,
            top_k=max(K_VALUES),
            candidate_pool_size=CANDIDATE_POOL_SIZE,
        )

        retrieved_by_question[question_id] = retrieved_chunks

    # Evaluate identical retrieval results at top-5, top-8 and top-10.
    results = evaluate_retrieval(
        evaluation_questions=questions,
        retrieved_by_question=retrieved_by_question,
        k_values=K_VALUES,
    )

    metric_labels = {
        "document_recall": "Document Recall",
        "hit_rate": "Hit Rate",
        "page_coverage": "Page Coverage",
        "passage_recall": "Passage Recall",
    }

    print("=" * 65)
    print("RETRIEVAL METRICS")
    print("=" * 65)

    print(f"Answerable questions   : {results['answerable_questions']}")
    print(f"Unanswerable questions : {results['unanswerable_questions']}")
    print()

    print(f"{'Metric':<22}", end="")

    for k in K_VALUES:
        print(f"{'@' + str(k):>12}", end="")

    print()
    print("-" * 58)

    for metric_key, label in metric_labels.items():
        print(f"{label:<22}", end="")

        for k in K_VALUES:
            value = results["metrics"][f"@{k}"][metric_key]

            formatted = f"{value:.2%}" if value is not None else "N/A"
            print(f"{formatted:>12}", end="")

        print()

    print()
    print(f"Mean Reciprocal Rank (MRR): {results['mrr']:.4f}")

    print()
    print("=" * 65)
    print("BENCHMARK COMPLETE")
    print("=" * 65)


if __name__ == "__main__":
    main()

