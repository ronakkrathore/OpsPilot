import json
from pathlib import Path

from opspilot.rag.evaluation_pipeline import QuestionEvaluationInput
from opspilot.rag.generator import GeneratedAnswer, SourceReference
from opspilot.rag.retriever import RetrievedChunk


def question_input_to_dict(
    item: QuestionEvaluationInput,
) -> dict:
    """Convert one question evaluation input into JSON-compatible data."""

    return {
        "id": item.question_id,
        "answer": item.generated_answer.answer,
        "sources": [
            {
                "chunk_id": source.chunk_id,
                "document_id": source.document_id,
                "filename": source.filename,
                "page_start": source.page_start,
                "page_end": source.page_end,
            }
            for source in item.generated_answer.sources
        ],
        "retrieved_chunks": [
            {
                "chunk_id": chunk.chunk_id,
                "document_id": chunk.document_id,
                "filename": chunk.filename,
                "department": chunk.department,
                "page_start": chunk.page_start,
                "page_end": chunk.page_end,
                "section_heading": chunk.section_heading,
                "text": chunk.text,
                "similarity": chunk.similarity,
            }
            for chunk in item.retrieved_chunks
        ],
    }


def question_input_from_dict(
    data: dict,
) -> QuestionEvaluationInput:
    """Reconstruct one question evaluation input from JSON data."""

    if not isinstance(data, dict):
        raise ValueError("Generated answer record must be a dictionary.")

    required_fields = {
        "id",
        "answer",
        "sources",
        "retrieved_chunks",
    }

    if not required_fields.issubset(data):
        missing = required_fields - data.keys()
        raise ValueError(
            f"Generated answer record is missing fields: {sorted(missing)}"
        )

    if not isinstance(data["id"], str) or not data["id"].strip():
        raise ValueError("Question ID must be a non-empty string.")

    if not isinstance(data["answer"], str) or not data["answer"].strip():
        raise ValueError("Generated answer must be a non-empty string.")

    if not isinstance(data["sources"], list):
        raise ValueError("'sources' must be a list.")

    if not isinstance(data["retrieved_chunks"], list):
        raise ValueError("'retrieved_chunks' must be a list.")

    try:
        if not all(isinstance(source, dict) for source in data["sources"]):
            raise ValueError("Every source reference must be a dictionary.")

        if not all(
            isinstance(chunk, dict)
            for chunk in data["retrieved_chunks"]
        ):
            raise ValueError("Every retrieved chunk must be a dictionary.")

        sources = tuple(
            SourceReference(**source)
            for source in data["sources"]
        )

        retrieved_chunks = tuple(
            RetrievedChunk(**chunk)
            for chunk in data["retrieved_chunks"]
        )

        generated_answer = GeneratedAnswer(
            answer=data["answer"],
            sources=sources,
        )

        return QuestionEvaluationInput(
            question_id=data["id"],
            generated_answer=generated_answer,
            retrieved_chunks=retrieved_chunks,
        )

    except (KeyError, TypeError) as exc:
        raise ValueError(
            f"Invalid generated answer record: {exc}"
        ) from exc


def save_generated_answers(
    path: Path,
    generated_inputs: list[QuestionEvaluationInput],
) -> None:
    """Save generated answers and retrieved evidence to JSON."""

    records = [
        question_input_to_dict(item)
        for item in generated_inputs
    ]

    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", encoding="utf-8") as file:
        json.dump(records, file, indent=2, ensure_ascii=False)


def load_generated_answers(
    path: Path,
) -> list[QuestionEvaluationInput]:
    """Load generated answers and retrieved evidence from JSON."""

    try:
        with path.open(encoding="utf-8") as file:
            records = json.load(file)
    except json.JSONDecodeError as exc:
        raise ValueError(
            f"Generated answers artifact contains invalid JSON: {exc}"
        ) from exc

    if not isinstance(records, list):
        raise ValueError("Generated answers artifact must be a JSON list.")

    generated_inputs = [
        question_input_from_dict(record)
        for record in records
    ]

    question_ids = [
        item.question_id
        for item in generated_inputs
    ]

    if len(question_ids) != len(set(question_ids)):
        raise ValueError("Generated answers artifact contains duplicate question IDs.")

    return generated_inputs