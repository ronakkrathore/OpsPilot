
import numpy as np
import pytest

from opspilot.rag.embeddings import EmbeddingModel, EMBEDDING_DIMENSION


@pytest.fixture(scope="module")
def embedding_model():
    return EmbeddingModel()


def test_model_loads_with_expected_dimension(embedding_model):
    assert embedding_model.model.get_embedding_dimension() == 384


def test_embed_text_returns_valid_embedding(embedding_model):
    embedding = embedding_model.embed_text(
        "Purchase orders require appropriate approval."
    )

    assert len(embedding) == EMBEDDING_DIMENSION
    assert all(isinstance(value, float) for value in embedding)
    assert np.isclose(np.linalg.norm(embedding), 1.0, atol=1e-5)


def test_embed_texts_returns_correct_number_of_embeddings(embedding_model):
    texts = [
        "Purchase orders require approval.",
        "Employees must follow information security policies.",
        "Customer complaints must be recorded.",
    ]

    embeddings = embedding_model.embed_texts(texts)

    assert len(embeddings) == len(texts)
    assert all(len(embedding) == EMBEDDING_DIMENSION for embedding in embeddings)


def test_embed_texts_returns_normalized_embeddings(embedding_model):
    embeddings = embedding_model.embed_texts(
        ["Finance approval controls.", "Inventory management procedures."]
    )

    for embedding in embeddings:
        assert np.isclose(np.linalg.norm(embedding), 1.0, atol=1e-5)


def test_embed_text_rejects_empty_text(embedding_model):
    with pytest.raises(ValueError, match="non-empty"):
        embedding_model.embed_text("")


def test_embed_texts_returns_empty_list_for_empty_input(embedding_model):
    assert embedding_model.embed_texts([]) == []


def test_embed_texts_rejects_empty_items(embedding_model):
    with pytest.raises(ValueError, match="non-empty"):
        embedding_model.embed_texts(["Valid text", "  "])


def test_missing_model_path_raises_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="not found"):
        EmbeddingModel(model_path=tmp_path / "missing-model")
