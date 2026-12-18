from typing import Any

import numpy as np
from sentence_transformers import SentenceTransformer


DEFAULT_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


class EmbeddingGenerator:
    """Generate normalized text embeddings using Sentence Transformers."""

    def __init__(
        self,
        model_name: str = DEFAULT_MODEL,
        device: str = "cpu",
        batch_size: int = 32,
    ):
        if batch_size <= 0:
            raise ValueError("batch_size must be greater than zero.")

        self.model_name = model_name
        self.device = device
        self.batch_size = batch_size
        self._model = None

    def _load_model(self) -> Any:
        """Load the embedding model once and reuse it."""
        if self._model is None:
            self._model = SentenceTransformer(
                self.model_name,
                device=self.device,
            )
        return self._model

    def warm_up(self) -> None:
        """Load the model during app startup, not during the first question."""
        self._load_model()

    def generate_embeddings(self, texts: list[str]) -> np.ndarray:
        """Convert text strings into normalized float32 embeddings."""
        if not isinstance(texts, list):
            raise TypeError("texts must be a list of strings.")

        if any(not isinstance(text, str) for text in texts):
            raise TypeError("Every item in texts must be a string.")

        if any(not text.strip() for text in texts):
            raise ValueError("Texts cannot contain empty strings.")

        if not texts:
            return np.empty((0, self.embedding_dimension), dtype=np.float32)

        model = self._load_model()
        embeddings = model.encode(
            texts,
            batch_size=self.batch_size,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return np.asarray(embeddings, dtype=np.float32)

    def generate_query_embedding(self, query: str) -> np.ndarray:
        """Generate one embedding for a search query."""
        if not isinstance(query, str):
            raise TypeError("Query must be a string.")
        if not query.strip():
            raise ValueError("Query cannot be empty.")
        return self.generate_embeddings([query])[0]

    @property
    def embedding_dimension(self) -> int:
        """Return the known MiniLM embedding dimension."""
        return 384
