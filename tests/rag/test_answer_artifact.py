import pytest
from opspilot.rag.answer_artifact import (
    load_generated_answers,
    save_generated_answers,
)
from opspilot.rag.evaluation_pipeline import QuestionEvaluationInput
from opspilot.rag.generator import GeneratedAnswer, SourceReference
from opspilot.rag.retriever import RetrievedChunk


def create_evaluation_input():
    chunk = RetrievedChunk(
        chunk_id="chunk-001",
        document_id="DOC-001",
        filename="policy.pdf",
        department="operations",
        page_start=2,
        page_end=3,
        section_heading="Approval Policy",
        text="Purchase requires approval.",
        similarity=0.95,
    )

    answer = GeneratedAnswer(
        answer="Purchase requires approval. [DOC-001, page 2]",
        sources=(
            SourceReference(
                chunk_id="chunk-001",
                document_id="DOC-001",
                filename="policy.pdf",
                page_start=2,
                page_end=3,
            ),
        ),
    )

    return QuestionEvaluationInput(
        question_id="RAG-001",
        generated_answer=answer,
        retrieved_chunks=(chunk,),
    )


def test_save_and_load_generated_answers(tmp_path):
    path = tmp_path / "generated_answers.json"

    original = [create_evaluation_input()]

    save_generated_answers(path, original)
    loaded = load_generated_answers(path)

    assert len(loaded) == 1

    assert loaded[0].question_id == "RAG-001"

    assert (
        loaded[0].generated_answer.answer
        == original[0].generated_answer.answer
    )

    assert (
        loaded[0].generated_answer.sources
        == original[0].generated_answer.sources
    )

    assert (
        loaded[0].retrieved_chunks
        == original[0].retrieved_chunks
    )


def test_save_creates_parent_directories(tmp_path):
    path = tmp_path / "nested" / "data" / "generated_answers.json"

    save_generated_answers(path, [create_evaluation_input()])

    assert path.exists()


def test_load_rejects_non_list_artifact(tmp_path):
    path = tmp_path / "generated_answers.json"
    path.write_text('{"id": "RAG-001"}', encoding="utf-8")

    import pytest

    with pytest.raises(ValueError, match="must be a JSON list"):
        load_generated_answers(path)

def test_load_rejects_non_dictionary_source(tmp_path):
    import json

    from opspilot.rag.answer_artifact import load_generated_answers

    path = tmp_path / "generated_answers.json"

    path.write_text(
        json.dumps([
            {
                "id": "RAG-001",
                "answer": "Test answer",
                "sources": ["invalid"],
                "retrieved_chunks": [],
            }
        ]),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="Every source reference"):
        load_generated_answers(path)


def test_load_rejects_non_dictionary_chunk(tmp_path):
    import json

    from opspilot.rag.answer_artifact import load_generated_answers

    path = tmp_path / "generated_answers.json"

    path.write_text(
        json.dumps([
            {
                "id": "RAG-001",
                "answer": "Test answer",
                "sources": [],
                "retrieved_chunks": ["invalid"],
            }
        ]),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="Every retrieved chunk"):
        load_generated_answers(path)

def test_load_rejects_duplicate_question_ids(tmp_path):
    import json

    from opspilot.rag.answer_artifact import load_generated_answers

    path = tmp_path / "generated_answers.json"

    record = {
        "id": "RAG-001",
        "answer": "Test answer",
        "sources": [],
        "retrieved_chunks": [],
    }

    path.write_text(
        json.dumps([record, record]),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="duplicate question IDs"):
        load_generated_answers(path)

def test_load_rejects_invalid_json(tmp_path):
    from opspilot.rag.answer_artifact import load_generated_answers

    path = tmp_path / "generated_answers.json"
    path.write_text("{invalid json", encoding="utf-8")

    with pytest.raises(ValueError, match="contains invalid JSON"):
        load_generated_answers(path)