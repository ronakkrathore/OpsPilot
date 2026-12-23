
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer

DEFAULT_MODEL_PATH = (
    Path.home()
    / ".cache/huggingface/hub"
    / "models--sentence-transformers--all-MiniLM-L6-v2"
    / "snapshots/1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
)

EMBEDDING_DIMENSION = 384


class EmbeddingModel:
    """Generate normalized text embeddings using a local Sentence Transformer."""

    def __init__(
        self,
        model_path: str | Path = DEFAULT_MODEL_PATH,
        device: str = "cpu",
    ) -> None:
        model_path = Path(model_path).expanduser()

        if not model_path.exists():
            raise FileNotFoundError(
                f"Embedding model not found at: {model_path}"
            )

        self.model = SentenceTransformer(
            str(model_path),
            device=device,
        )

        actual_dimension = self.model.get_embedding_dimension()
        if actual_dimension != EMBEDDING_DIMENSION:
            raise ValueError(
                f"Expected {EMBEDDING_DIMENSION} dimensions, "
                f"got {actual_dimension}"
            )

    def embed_text(self, text: str) -> list[float]:
        """Generate an embedding for a single text."""
        if not isinstance(text, str) or not text.strip():
            raise ValueError("Text must be a non-empty string.")

        embedding = self.model.encode(
            text,
            normalize_embeddings=True,
            convert_to_numpy=True,
        )

        return embedding.tolist()

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        """Generate embeddings for multiple texts."""
        if not texts:
            return []

        if any(not isinstance(text, str) or not text.strip() for text in texts):
            raise ValueError("All texts must be non-empty strings.")

        embeddings = self.model.encode(
            texts,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )

        return embeddings.tolist()
