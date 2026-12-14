"""Embedding generation service using FastEmbed (BAAI/bge-small-en-v1.5)."""

import math
import threading
from typing import Optional
from fastembed import TextEmbedding


class EmbeddingError(Exception):
    """Raised when embedding generation fails or receives invalid input."""


class EmbeddingService:
    """Generates dense vector embeddings for document passages and search queries."""

    def __init__(
        self,
        model_name: str = "BAAI/bge-small-en-v1.5",
        model: Optional[TextEmbedding] = None,
    ) -> None:
        self.model_name = model_name
        self._model: Optional[TextEmbedding] = model
        self._lock = threading.Lock()
        self._dimension: Optional[int] = None

    def _get_model(self) -> TextEmbedding:
        """Lazily initialize and reuse a single FastEmbed model instance."""
        if self._model is None:
            with self._lock:
                if self._model is None:
                    try:
                        self._model = TextEmbedding(model_name=self.model_name)
                    except Exception as exc:
                        raise EmbeddingError(
                            f"Failed to load embedding model '{self.model_name}': {exc}"
                        ) from exc
        return self._model

    @property
    def dimension(self) -> int:
        """Return embedding vector dimensionality."""
        if self._dimension is None:
            model = self._get_model()
            if hasattr(model, "embedding_size"):
                self._dimension = int(model.embedding_size)
            else:
                sample = self.embed_query("dimension check")
                self._dimension = len(sample)
        return self._dimension

    def _validate_vector(self, vector: list[float]) -> list[float]:
        if not vector:
            raise EmbeddingError("Generated embedding vector is empty.")
        if not all(isinstance(v, (int, float)) and math.isfinite(v) for v in vector):
            raise EmbeddingError("Generated embedding contains non-finite values.")
        if self._dimension is None:
            self._dimension = len(vector)
        elif len(vector) != self._dimension:
            raise EmbeddingError(
                f"Inconsistent embedding dimension: expected {self._dimension}, got {len(vector)}."
            )
        return [float(v) for v in vector]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Generate passage embeddings for a non-empty list of document chunks."""
        if not texts:
            raise EmbeddingError("Cannot generate embeddings for an empty list of texts.")

        cleaned_texts: list[str] = []
        for idx, text in enumerate(texts):
            if not isinstance(text, str) or not text.strip():
                raise EmbeddingError(f"Document chunk at index {idx} is empty.")
            cleaned_texts.append(text.strip())

        model = self._get_model()
        try:
            raw_vectors = list(model.passage_embed(cleaned_texts))
        except Exception as exc:
            raise EmbeddingError(f"Document embedding generation failed: {exc}") from exc

        if len(raw_vectors) != len(cleaned_texts):
            raise EmbeddingError(
                f"Expected {len(cleaned_texts)} embeddings, received {len(raw_vectors)}."
            )

        return [self._validate_vector(vec.tolist()) for vec in raw_vectors]

    def embed_query(self, query: str) -> list[float]:
        """Generate a query embedding for a user question."""
        if not isinstance(query, str) or not query.strip():
            raise EmbeddingError("Cannot generate embedding for an empty query.")

        model = self._get_model()
        try:
            vectors = list(model.query_embed(query.strip()))
        except Exception as exc:
            raise EmbeddingError(f"Query embedding generation failed: {exc}") from exc

        if not vectors:
            raise EmbeddingError("Query embedding returned no vectors.")

        return self._validate_vector(vectors[0].tolist())

