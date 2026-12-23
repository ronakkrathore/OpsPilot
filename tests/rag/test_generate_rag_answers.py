
from unittest.mock import AsyncMock, MagicMock, call, patch

import pytest

from opspilot.rag.generator import GeneratedAnswer, RAGGenerator
from opspilot.rag.retriever import RetrievedChunk
from scripts import generate_rag_answers
from groq import APIConnectionError
from scripts.generate_rag_answers import generate_with_retry


@pytest.mark.asyncio
async def test_generate_answers_processes_all_questions(monkeypatch):
    questions = [
        {"id": "RAG-001", "question": "Question one?"},
        {"id": "RAG-002", "question": "Question two?"},
    ]

    monkeypatch.setattr(
        generate_rag_answers,
        "load_evaluation_questions",
        lambda: questions,
    )

    monkeypatch.setattr(
        generate_rag_answers,
        "load_generated_answers",
        lambda path: [],
    )

    embedding_model = MagicMock()
    generator = MagicMock()

    generated_answer = GeneratedAnswer(
        answer="Test answer.",
        sources=(),
    )

    generator.generate = AsyncMock(return_value=generated_answer)

    embedding_constructor = MagicMock(return_value=embedding_model)
    generator_constructor = MagicMock(return_value=generator)

    retrieval_mock = MagicMock(return_value=[])
    save_mock = MagicMock()

    monkeypatch.setattr(
        generate_rag_answers,
        "EmbeddingModel",
        embedding_constructor,
    )
    monkeypatch.setattr(
        generate_rag_answers,
        "RAGGenerator",
        generator_constructor,
    )
    monkeypatch.setattr(
        generate_rag_answers,
        "retrieve_reranked_chunks",
        retrieval_mock,
    )
    monkeypatch.setattr(
        generate_rag_answers,
        "save_generated_answers",
        save_mock,
    )

    await generate_rag_answers.generate_answers()

    embedding_constructor.assert_called_once_with()
    generator_constructor.assert_called_once_with()

    assert retrieval_mock.call_count == 2
    assert generator.generate.await_count == 2

    for retrieval_call in retrieval_mock.call_args_list:
        assert retrieval_call.kwargs["top_k"] == 8
        assert retrieval_call.kwargs["candidate_pool_size"] == 30
        assert retrieval_call.kwargs["embedding_model"] is embedding_model

    # Two checkpoint saves + one final artifact save.
    assert save_mock.call_count == 3

    save_paths = [
        call.kwargs["path"]
        for call in save_mock.call_args_list
    ]

    assert save_paths == [
        generate_rag_answers.CHECKPOINT_PATH,
        generate_rag_answers.CHECKPOINT_PATH,
        generate_rag_answers.OUTPUT_PATH,
    ]

    saved_inputs = save_mock.call_args.kwargs["generated_inputs"]

    assert len(saved_inputs) == 2
    assert saved_inputs[0].question_id == "RAG-001"
    assert saved_inputs[1].question_id == "RAG-002"


@pytest.mark.asyncio
async def test_generate_answers_does_not_save_partial_results(monkeypatch):
    questions = [
        {"id": "RAG-001", "question": "Question one?"},
        {"id": "RAG-002", "question": "Question two?"},
    ]

    monkeypatch.setattr(
        generate_rag_answers,
        "load_evaluation_questions",
        lambda: questions,
    )

    monkeypatch.setattr(
        generate_rag_answers,
        "load_generated_answers",
        lambda path: [],
    )

    generator = MagicMock()
    generator.generate = AsyncMock(
        side_effect=[
            GeneratedAnswer(answer="First answer.", sources=()),
            RuntimeError("Groq API failure"),
        ]
    )

    monkeypatch.setattr(
        generate_rag_answers,
        "EmbeddingModel",
        MagicMock(),
    )
    monkeypatch.setattr(
        generate_rag_answers,
        "RAGGenerator",
        MagicMock(return_value=generator),
    )
    monkeypatch.setattr(
        generate_rag_answers,
        "retrieve_reranked_chunks",
        MagicMock(return_value=[]),
    )

    save_mock = MagicMock()

    monkeypatch.setattr(
        generate_rag_answers,
        "save_generated_answers",
        save_mock,
    )

    with pytest.raises(RuntimeError, match="Groq API failure"):
        await generate_rag_answers.generate_answers()

    # First answer was checkpointed.
    assert save_mock.call_count == 1

    saved_call = save_mock.call_args

    assert saved_call.kwargs["path"] == generate_rag_answers.CHECKPOINT_PATH

    saved_inputs = saved_call.kwargs["generated_inputs"]

    assert len(saved_inputs) == 1
    assert saved_inputs[0].question_id == "RAG-001"


@pytest.mark.asyncio
async def test_generate_with_retry_succeeds_after_connection_error():
    generator = RAGGenerator()
    expected = object()

    generator.generate = AsyncMock(
        side_effect=[
            APIConnectionError(request=None),
            expected,
        ]
    )

    with patch(
        "scripts.generate_rag_answers.asyncio.sleep",
        new_callable=AsyncMock,
    ) as mock_sleep:
        result = await generate_with_retry(
            generator=generator,
            question="Test question",
            chunks=[],
        )

    assert result is expected
    assert generator.generate.await_count == 2
    mock_sleep.assert_awaited_once_with(2)


@pytest.mark.asyncio
async def test_generate_with_retry_raises_after_max_attempts():
    generator = RAGGenerator()

    generator.generate = AsyncMock(
        side_effect=APIConnectionError(request=None)
    )

    with patch(
        "scripts.generate_rag_answers.asyncio.sleep",
        new_callable=AsyncMock,
    ) as mock_sleep:
        with pytest.raises(APIConnectionError):
            await generate_with_retry(
                generator=generator,
                question="Test question",
                chunks=[],
            )

    assert generator.generate.await_count == 3
    assert mock_sleep.await_count == 2


@pytest.mark.asyncio
async def test_generate_answers_resumes_from_checkpoint(monkeypatch, tmp_path):
    questions = [
        {"id": "RAG-001", "question": "Question one?"},
        {"id": "RAG-002", "question": "Question two?"},
    ]

    existing_answer = MagicMock()
    existing_answer.question_id = "RAG-001"

    monkeypatch.setattr(
        generate_rag_answers,
        "load_evaluation_questions",
        lambda: questions,
    )

    checkpoint_path = tmp_path / "generated_answers.checkpoint.json"
    checkpoint_path.touch()

    monkeypatch.setattr(
        generate_rag_answers,
        "CHECKPOINT_PATH",
        checkpoint_path,
    )

    monkeypatch.setattr(
        generate_rag_answers,
        "load_generated_answers",
        lambda path: [existing_answer],
    )

    generator = MagicMock()
    generator.generate = AsyncMock(
        return_value=GeneratedAnswer(
            answer="Second answer.",
            sources=(),
        )
    )

    retrieval_mock = MagicMock(return_value=[])
    save_mock = MagicMock()

    monkeypatch.setattr(
        generate_rag_answers,
        "EmbeddingModel",
        MagicMock(),
    )
    monkeypatch.setattr(
        generate_rag_answers,
        "RAGGenerator",
        MagicMock(return_value=generator),
    )
    monkeypatch.setattr(
        generate_rag_answers,
        "retrieve_reranked_chunks",
        retrieval_mock,
    )
    monkeypatch.setattr(
        generate_rag_answers,
        "save_generated_answers",
        save_mock,
    )

    await generate_rag_answers.generate_answers()

    # Only RAG-002 should be retrieved and generated.
    assert retrieval_mock.call_count == 1
    assert generator.generate.await_count == 1

    assert retrieval_mock.call_args.kwargs["question"] == "Question two?"

    # One checkpoint save and one final artifact save.
    assert save_mock.call_count == 2

    assert save_mock.call_args_list[0].kwargs["path"] == (
        generate_rag_answers.CHECKPOINT_PATH
    )
    assert save_mock.call_args_list[1].kwargs["path"] == (
        generate_rag_answers.OUTPUT_PATH
    )

    final_inputs = save_mock.call_args.kwargs["generated_inputs"]

    assert len(final_inputs) == 2
    assert {item.question_id for item in final_inputs} == {
        "RAG-001",
        "RAG-002",
    }