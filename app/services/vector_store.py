"""Persistent ChromaDB vector store service with strict document isolation."""

from dataclasses import dataclass
from pathlib import Path
from typing import Optional
import chromadb
from chromadb.api import ClientAPI
from chromadb.api.models.Collection import Collection

from app.services.text_splitter import DocumentChunk


class VectorStoreError(Exception):
    """Raised when ChromaDB storage, query, or deletion fails."""


@dataclass(frozen=True)
class VectorSearchMatch:
    """Single matched chunk returned from ChromaDB similarity search."""

    chunk_id: str
    document_id: str
    page_number: int
    chunk_index: int
    text: str
    relevance_score: float


class VectorStoreService:
    """Manages persistent cosine-similarity vector storage in ChromaDB."""

    COLLECTION_NAME = "documind_chunks"

    def __init__(
        self,
        persist_path: str | Path,
        collection_name: str = COLLECTION_NAME,
        client: Optional[ClientAPI] = None,
    ) -> None:
        self.persist_path = Path(persist_path)
        self.collection_name = collection_name
        self.persist_path.mkdir(parents=True, exist_ok=True)

        try:
            self._client: ClientAPI = client or chromadb.PersistentClient(
                path=str(self.persist_path)
            )
            self._collection: Collection = self._client.get_or_create_collection(
                name=self.collection_name,
                metadata={"hnsw:space": "cosine"},
            )
        except Exception as exc:
            raise VectorStoreError(f"Failed to initialize ChromaDB: {exc}") from exc

    @staticmethod
    def build_chunk_id(document_id: str, page_number: int, chunk_index: int) -> str:
        """Create a deterministic unique vector ID for a document chunk."""
        return f"{document_id}::p{page_number}::c{chunk_index}"

    def add_chunks(
        self,
        chunks: list[DocumentChunk],
        embeddings: list[list[float]],
    ) -> int:
        """Upsert document chunks and embeddings into ChromaDB safely."""
        if not chunks:
            raise VectorStoreError("Cannot insert an empty list of chunks.")
        if len(chunks) != len(embeddings):
            raise VectorStoreError(
                f"Chunk count ({len(chunks)}) does not match embedding count ({len(embeddings)})."
            )

        ids: list[str] = []
        documents: list[str] = []
        metadatas: list[dict[str, str | int]] = []
        seen_ids: set[str] = set()

        for chunk in chunks:
            chunk_id = self.build_chunk_id(
                chunk.document_id, chunk.page_number, chunk.chunk_index
            )
            if chunk_id in seen_ids:
                # Guarantee uniqueness even if duplicate indices are passed
                suffix = len(seen_ids)
                chunk_id = f"{chunk_id}::dup{suffix}"
            seen_ids.add(chunk_id)
            ids.append(chunk_id)
            documents.append(chunk.text)
            metadatas.append(chunk.to_metadata())

        try:
            self._collection.upsert(
                ids=ids,
                embeddings=embeddings,
                documents=documents,
                metadatas=metadatas,
            )
        except Exception as exc:
            raise VectorStoreError(f"Failed to store chunks in ChromaDB: {exc}") from exc

        return len(ids)

    def count_document_chunks(self, document_id: str) -> int:
        """Return the number of vectors stored for a specific document ID."""
        if not document_id or not document_id.strip():
            return 0
        try:
            result = self._collection.get(
                where={"document_id": document_id.strip()},
                include=[],
            )
            return len(result.get("ids", []))
        except Exception as exc:
            raise VectorStoreError(
                f"Failed to count vectors for document '{document_id}': {exc}"
            ) from exc

    def search(
        self,
        query_embedding: list[float],
        document_id: str,
        top_k: int = 4,
    ) -> list[VectorSearchMatch]:
        """Search for the top_k most similar chunks scoped strictly to document_id."""
        if not document_id or not document_id.strip():
            raise VectorStoreError("document_id is required for vector search.")
        if not query_embedding:
            raise VectorStoreError("query_embedding must not be empty.")
        if top_k <= 0:
            raise VectorStoreError("top_k must be greater than 0.")

        doc_id = document_id.strip()
        available = self.count_document_chunks(doc_id)
        if available == 0:
            return []

        n_results = min(top_k, available)

        try:
            results = self._collection.query(
                query_embeddings=[query_embedding],
                n_results=n_results,
                where={"document_id": doc_id},
                include=["documents", "metadatas", "distances"],
            )
        except Exception as exc:
            raise VectorStoreError(
                f"ChromaDB similarity search failed for document '{doc_id}': {exc}"
            ) from exc

        ids_batch = results.get("ids") or [[]]
        docs_batch = results.get("documents") or [[]]
        metas_batch = results.get("metadatas") or [[]]
        dists_batch = results.get("distances") or [[]]

        matches: list[VectorSearchMatch] = []
        for chunk_id, text, meta, distance in zip(
            ids_batch[0], docs_batch[0], metas_batch[0], dists_batch[0]
        ):
            if not meta or meta.get("document_id") != doc_id:
                continue
            # Cosine distance d in [0, 2] -> cosine similarity in [0, 1] (clamped)
            similarity = max(0.0, min(1.0, 1.0 - float(distance)))
            matches.append(
                VectorSearchMatch(
                    chunk_id=str(chunk_id),
                    document_id=str(meta["document_id"]),
                    page_number=int(meta["page_number"]),
                    chunk_index=int(meta["chunk_index"]),
                    text=str(text),
                    relevance_score=round(similarity, 4),
                )
            )

        matches.sort(key=lambda item: item.relevance_score, reverse=True)
        return matches

    def delete_document(self, document_id: str) -> int:
        """Delete all vectors belonging to document_id and return deleted count."""
        if not document_id or not document_id.strip():
            raise VectorStoreError("document_id is required for deletion.")

        doc_id = document_id.strip()
        count_before = self.count_document_chunks(doc_id)
        if count_before == 0:
            return 0

        try:
            self._collection.delete(where={"document_id": doc_id})
        except Exception as exc:
            raise VectorStoreError(
                f"Failed to delete vectors for document '{doc_id}': {exc}"
            ) from exc

        return count_before

