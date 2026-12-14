"""Semantic retrieval service with configurable relevance filtering."""

from dataclasses import dataclass
from typing import Optional

from app.services.embedding_service import EmbeddingService
from app.services.vector_store import VectorSearchMatch, VectorStoreService


@dataclass(frozen=True)
class RetrievalResult:
    """Result of semantic retrieval including relevance validation."""

    matches: list[VectorSearchMatch]
    has_relevant_context: bool
    best_score: float


class RetrievalService:
    """Retrieves top-k relevant document chunks from ChromaDB."""

    def __init__(
        self,
        embedding_service: EmbeddingService,
        vector_store: VectorStoreService,
        top_k: int = 4,
        relevance_threshold: float = 0.55,
    ) -> None:
        self.embedding_service = embedding_service
        self.vector_store = vector_store
        self.top_k = top_k
        self.relevance_threshold = relevance_threshold

    def retrieve(
        self,
        question: str,
        document_id: str,
        top_k: Optional[int] = None,
        relevance_threshold: Optional[float] = None,
    ) -> RetrievalResult:
        """Retrieve relevant chunks for a question scoped to a single document."""
        if not question or not question.strip():
            raise ValueError("Question must not be empty.")
        if not document_id or not document_id.strip():
            raise ValueError("document_id must not be empty.")

        k = top_k if top_k is not None else self.top_k
        threshold = (
            relevance_threshold
            if relevance_threshold is not None
            else self.relevance_threshold
        )

        query_vector = self.embedding_service.embed_query(question.strip())
        raw_matches = self.vector_store.search(
            query_embedding=query_vector,
            document_id=document_id.strip(),
            top_k=k,
        )

        if not raw_matches:
            return RetrievalResult(matches=[], has_relevant_context=False, best_score=0.0)

        best_score = max(match.relevance_score for match in raw_matches)
        relevant_matches = [
            match for match in raw_matches if match.relevance_score >= threshold
        ]

        return RetrievalResult(
            matches=relevant_matches,
            has_relevant_context=bool(relevant_matches),
            best_score=best_score,
        )

