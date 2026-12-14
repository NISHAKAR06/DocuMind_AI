"""Tests for embeddings, ChromaDB storage, similarity search, and document isolation."""

from pathlib import Path
import pytest

from app.services.embedding_service import EmbeddingError
from app.services.retrieval_service import RetrievalService
from app.services.text_splitter import DocumentChunk
from app.services.vector_store import VectorStoreService


def test_embedding_generation_and_validation(shared_embedding_service):
    doc_vectors = shared_embedding_service.embed_documents(
        [
            "Retrieval-Augmented Generation combines vector search with language models.",
            "ChromaDB persists embeddings locally on disk.",
        ]
    )
    query_vector = shared_embedding_service.embed_query("What is RAG?")

    assert len(doc_vectors) == 2
    assert len(doc_vectors[0]) == 384
    assert len(doc_vectors[1]) == 384
    assert len(query_vector) == 384

    with pytest.raises(EmbeddingError):
        shared_embedding_service.embed_documents([])

    with pytest.raises(EmbeddingError):
        shared_embedding_service.embed_documents(["valid text", "   "])

    with pytest.raises(EmbeddingError):
        shared_embedding_service.embed_query("   ")


def test_chromadb_insertion_upsert_and_similarity_search(
    tmp_path: Path, shared_embedding_service
):
    store = VectorStoreService(persist_path=tmp_path / "chroma")
    chunks = [
        DocumentChunk(
            document_id="doc-a",
            page_number=1,
            chunk_index=0,
            text="FastAPI is a high-performance Python web framework for building APIs.",
        ),
        DocumentChunk(
            document_id="doc-a",
            page_number=2,
            chunk_index=1,
            text="Photosynthesis converts sunlight into chemical energy in plants.",
        ),
    ]
    embeddings = shared_embedding_service.embed_documents([c.text for c in chunks])

    inserted = store.add_chunks(chunks, embeddings)
    assert inserted == 2
    assert store.count_document_chunks("doc-a") == 2

    # Re-inserting same chunk IDs should upsert safely without raising duplicate ID errors
    inserted_again = store.add_chunks(chunks, embeddings)
    assert inserted_again == 2
    assert store.count_document_chunks("doc-a") == 2

    q_vec = shared_embedding_service.embed_query("Which framework is used to build Python APIs?")
    matches = store.search(query_embedding=q_vec, document_id="doc-a", top_k=2)

    assert len(matches) == 2
    assert matches[0].page_number == 1
    assert "FastAPI" in matches[0].text
    assert matches[0].relevance_score > matches[1].relevance_score


def test_document_specific_isolation_and_relevance_filtering(
    tmp_path: Path, shared_embedding_service
):
    store = VectorStoreService(persist_path=tmp_path / "chroma_iso")

    doc_a_chunks = [
        DocumentChunk(
            document_id="doc-alpha",
            page_number=1,
            chunk_index=0,
            text="Quantum entanglement occurs when particles share interdependent quantum states.",
        )
    ]
    doc_b_chunks = [
        DocumentChunk(
            document_id="doc-beta",
            page_number=4,
            chunk_index=0,
            text="PostgreSQL uses Write-Ahead Logging (WAL) to guarantee crash recovery.",
        )
    ]

    store.add_chunks(
        doc_a_chunks,
        shared_embedding_service.embed_documents([c.text for c in doc_a_chunks]),
    )
    store.add_chunks(
        doc_b_chunks,
        shared_embedding_service.embed_documents([c.text for c in doc_b_chunks]),
    )

    retrieval = RetrievalService(
        embedding_service=shared_embedding_service,
        vector_store=store,
        top_k=4,
        relevance_threshold=0.50,
    )

    # Asking about PostgreSQL inside doc-alpha must NOT leak doc-beta chunks
    res_alpha = retrieval.retrieve(
        question="How does PostgreSQL guarantee crash recovery?",
        document_id="doc-alpha",
    )
    assert res_alpha.has_relevant_context is False
    assert res_alpha.matches == []

    # Asking about PostgreSQL inside doc-beta MUST return doc-beta page 4
    res_beta = retrieval.retrieve(
        question="How does PostgreSQL guarantee crash recovery?",
        document_id="doc-beta",
    )
    assert res_beta.has_relevant_context is True
    assert len(res_beta.matches) == 1
    assert res_beta.matches[0].document_id == "doc-beta"
    assert res_beta.matches[0].page_number == 4

