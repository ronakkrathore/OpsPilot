
import asyncio
import json
from pathlib import Path

from opspilot.rag.embeddings import EmbeddingModel
from opspilot.rag.evaluation_pipeline import QuestionEvaluationInput
from opspilot.rag.generator import RAGGenerator
from opspilot.rag.retriever import retrieve_reranked_chunks
from groq import APIConnectionError, APITimeoutError, InternalServerError,RateLimitError
from opspilot.rag.answer_artifact import (
    load_generated_answers,
    save_generated_answers,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]

EVALUATION_PATH = (
    PROJECT_ROOT
    / "data"
    / "evaluation"
    / "rag"
    / "rag_evaluation.json"
)

OUTPUT_PATH = (
    PROJECT_ROOT
    / "data"
    / "evaluation"
    / "rag"
    / "generated_answers.json"
)
CHECKPOINT_PATH = (
    PROJECT_ROOT
    / "data"
    / "evaluation"
    / "rag"
    / "generated_answers.checkpoint.json"
)

TOP_K = 8
CANDIDATE_POOL_SIZE = 30


def load_evaluation_questions() -> list[dict]:
    """Load the RAG evaluation dataset."""

    with EVALUATION_PATH.open(encoding="utf-8") as file:
        questions = json.load(file)

    if not isinstance(questions, list):
        raise ValueError("RAG evaluation dataset must be a JSON list.")

    return questions

async def generate_with_retry(
    generator: RAGGenerator,
    question: str,
    chunks: list,
    max_attempts: int = 3,
):
    for attempt in range(1, max_attempts + 1):
        try:
            return await generator.generate(
                question=question,
                chunks=chunks,
            )
        except (
            APIConnectionError,
            APITimeoutError,
            InternalServerError,
            RateLimitError,
        ):
            if attempt == max_attempts:
                raise

            delay = 2 ** attempt
            print(
                f"Transient Groq error. "
                f"Retrying in {delay}s "
                f"(attempt {attempt + 1}/{max_attempts})...",
                flush=True,
            )
            await asyncio.sleep(delay)

async def generate_answers() -> None:
    """Generate and save answers for the complete RAG evaluation dataset."""

    questions = load_evaluation_questions()

   

    if CHECKPOINT_PATH.exists():
        generated_inputs = load_generated_answers(CHECKPOINT_PATH)
    else:
        generated_inputs = []

    evaluation_ids = {item["id"] for item in questions}
    checkpoint_ids = {item.question_id for item in generated_inputs}

    if not checkpoint_ids.issubset(evaluation_ids):
        raise ValueError(
            "Checkpoint contains question IDs not present in the evaluation dataset."
        )
    

    if len(checkpoint_ids) != len(generated_inputs):
        raise ValueError("Checkpoint contains duplicate question IDs.")


    embedding_model = EmbeddingModel()
    generator = RAGGenerator()

    print(
        f"Resuming generation: {len(generated_inputs)}/{len(questions)} "
        "questions already completed.",
        flush=True,
    )

    for index, item in enumerate(questions, start=1):
        if item["id"] in checkpoint_ids:
            print(
                f"[{index}/{len(questions)}] Skipping {item['id']} (already completed)",
                flush=True,
            )
            continue
        question_id = item["id"]
        question = item["question"]

        print(
            f"[{index}/{len(questions)}] Generating answer for {question_id}",
            flush=True,
        )

        retrieved_chunks = retrieve_reranked_chunks(
            question=question,
            embedding_model=embedding_model,
            top_k=TOP_K,
            candidate_pool_size=CANDIDATE_POOL_SIZE,
        )

        generated_answer = await generate_with_retry(
            generator=generator,
            question=question,
            chunks=retrieved_chunks,
        )

        generated_inputs.append(
            QuestionEvaluationInput(
                question_id=question_id,
                generated_answer=generated_answer,
                retrieved_chunks=tuple(retrieved_chunks),
            )
        )

        checkpoint_ids.add(question_id)

        save_generated_answers(
            path=CHECKPOINT_PATH,
            generated_inputs=generated_inputs,
        )

    if checkpoint_ids != evaluation_ids:
        missing_ids = evaluation_ids - checkpoint_ids
        raise RuntimeError(
            f"Generation incomplete. Missing question IDs: {sorted(missing_ids)}"
        )

    save_generated_answers(
        path=OUTPUT_PATH,
        generated_inputs=generated_inputs,
    )

    print(
        f"\nSuccessfully generated {len(generated_inputs)} answers."
    )
    print(f"Saved artifact: {OUTPUT_PATH}")


if __name__ == "__main__":
    asyncio.run(generate_answers())
