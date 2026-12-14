"""End-to-end Retrieval-Augmented Generation (RAG) orchestration pipeline."""

import json
import logging
import time
import uuid
from pathlib import Path
from typing import Iterator, Optional

from app.schemas.chat_schema import ChatResponse, LLMConfig, SourceReference
from app.services.embedding_service import EmbeddingService
from app.services.llm_service import (
    LLMService,
    LLMServiceError,
    build_ephemeral_llm_service,
)
from app.services.pdf_processor import PDFProcessor
from app.services.request_queue import LLMRequestQueue
from app.services.retrieval_service import RetrievalService
from app.services.text_splitter import TextSplitterService
from app.services.vector_store import VectorSearchMatch, VectorStoreService

logger = logging.getLogger(__name__)


NOT_FOUND_MESSAGE = (
    "The requested information was not found in the uploaded document."
)

_NOT_FOUND_PHRASES = (
    "not found in the uploaded document",
    "not found in the provided",
    "not found in the document",
    "not mentioned in the uploaded document",
    "not mentioned in the provided",
    "not available in the uploaded document",
    "information is not available in the",
    "does not contain information",
    "does not mention",
)


class RAGPipeline:
    """Orchestrates document ingestion and grounded question answering."""

    def __init__(
        self,
        pdf_processor: PDFProcessor,
        text_splitter: TextSplitterService,
        embedding_service: EmbeddingService,
        vector_store: VectorStoreService,
        retrieval_service: RetrievalService,
        llm_service: LLMService,
        request_queue: Optional[LLMRequestQueue] = None,
    ) -> None:
        self.pdf_processor = pdf_processor
        self.text_splitter = text_splitter
        self.embedding_service = embedding_service
        self.vector_store = vector_store
        self.retrieval_service = retrieval_service
        self.llm_service = llm_service
        self.request_queue = request_queue or LLMRequestQueue()

    def ingest_document(self, document_id: str, file_path: Path) -> tuple[int, int]:
        """Extract text, chunk, embed, and store vectors for an uploaded PDF.

        Returns a tuple of (total_pages, total_chunks).
        """
        pipeline_start = time.perf_counter()

        step_start = time.perf_counter()
        extraction = self.pdf_processor.extract_text(file_path)
        logger.info(
            "[INGEST 3/6] Extracted text via PyMuPDF | doc_id=%s | pages_with_text=%d/%d | time=%.2fs",
            document_id,
            len(extraction.pages),
            extraction.total_pages,
            time.perf_counter() - step_start,
        )

        step_start = time.perf_counter()
        chunks = self.text_splitter.split_pages(
            document_id=document_id,
            pages=extraction.pages,
        )
        if not chunks:
            raise ValueError("Document yielded zero text chunks after splitting.")
        logger.info(
            "[INGEST 4/6] Split pages into token chunks | doc_id=%s | chunks=%d (size=%d, overlap=%d) | time=%.2fs",
            document_id,
            len(chunks),
            self.text_splitter.chunk_size,
            self.text_splitter.chunk_overlap,
            time.perf_counter() - step_start,
        )

        step_start = time.perf_counter()
        texts = [chunk.text for chunk in chunks]
        embeddings = self.embedding_service.embed_documents(texts)
        logger.info(
            "[INGEST 5/6] Generated embeddings (%s) | doc_id=%s | vectors=%d | dim=%d | time=%.2fs",
            self.embedding_service.model_name,
            document_id,
            len(embeddings),
            len(embeddings[0]) if embeddings else 0,
            time.perf_counter() - step_start,
        )

        step_start = time.perf_counter()
        stored_count = self.vector_store.add_chunks(chunks=chunks, embeddings=embeddings)
        logger.info(
            "[INGEST 6/6] Persisted vectors in ChromaDB (cosine) | doc_id=%s | stored=%d | step_time=%.2fs | total_time=%.2fs",
            document_id,
            stored_count,
            time.perf_counter() - step_start,
            time.perf_counter() - pipeline_start,
        )

        return extraction.total_pages, len(chunks)

    @staticmethod
    def _prepare_context(matches: list[VectorSearchMatch]) -> str:
        """Format retrieved chunks with page citations for LLM grounding."""
        sections: list[str] = []
        for match in matches:
            sections.append(f"[Page {match.page_number}]\n{match.text}")
        return "\n\n---\n\n".join(sections)

    @staticmethod
    def _deduplicate_sources(matches: list[VectorSearchMatch]) -> list[SourceReference]:
        """Deduplicate page references while retaining the highest relevance score per page."""
        best_by_page: dict[int, float] = {}
        for match in matches:
            existing = best_by_page.get(match.page_number)
            if existing is None or match.relevance_score > existing:
                best_by_page[match.page_number] = match.relevance_score

        sorted_pages = sorted(
            best_by_page.items(),
            key=lambda item: (-item[1], item[0]),
        )
        return [
            SourceReference(page_number=page, relevance_score=round(score, 4))
            for page, score in sorted_pages
        ]

    def _resolve_llm_service(self, llm_config: Optional[LLMConfig]) -> LLMService:
        """Return default LLMService or a transient per-request service without storing config."""
        return build_ephemeral_llm_service(llm_config, self.llm_service)

    def answer_question(
        self,
        document_id: str,
        question: str,
        llm_config: Optional[LLMConfig] = None,
    ) -> ChatResponse:
        """Run semantic retrieval, relevance validation, and grounded LLM generation."""
        rag_start = time.perf_counter()
        active_llm = self._resolve_llm_service(llm_config)

        logger.info(
            "[RAG 1/5] Embedding query & searching ChromaDB | doc_id=%s | top_k=%d | threshold=%.2f",
            document_id,
            self.retrieval_service.top_k,
            self.retrieval_service.relevance_threshold,
        )
        retrieval_start = time.perf_counter()
        retrieval = self.retrieval_service.retrieve(
            question=question,
            document_id=document_id,
        )
        retrieval_elapsed = time.perf_counter() - retrieval_start

        # Do not invoke the LLM when retrieval fails relevance validation
        if not retrieval.has_relevant_context or not retrieval.matches:
            logger.info(
                "[RAG 2/5] Relevance check FAILED | doc_id=%s | best_score=%.4f < threshold=%.2f | skipping LLM | total_time=%.2fs",
                document_id,
                retrieval.best_score,
                self.retrieval_service.relevance_threshold,
                time.perf_counter() - rag_start,
            )
            return ChatResponse(
                answer=NOT_FOUND_MESSAGE,
                sources=[],
                status="not_found",
            )

        matched_summary = [
            f"p{m.page_number}:{m.relevance_score:.3f}" for m in retrieval.matches
        ]
        logger.info(
            "[RAG 2/5] Relevance check PASSED | doc_id=%s | kept=%d chunks (%s) | best_score=%.4f | time=%.2fs",
            document_id,
            len(retrieval.matches),
            ", ".join(matched_summary),
            retrieval.best_score,
            retrieval_elapsed,
        )

        context = self._prepare_context(retrieval.matches)
        logger.info(
            "[RAG 3/5] Prepared grounded context | doc_id=%s | context_chars=%d",
            document_id,
            len(context),
        )

        job_id = uuid.uuid4().hex[:8]
        acquired = False
        try:
            self.request_queue.acquire_turn(job_id)
            acquired = True

            llm_start = time.perf_counter()
            logger.info(
                "[RAG 4/5] Calling LLM | job=%s | provider=%s | model=%s | temp=%.2f",
                job_id,
                active_llm.provider,
                active_llm.model,
                active_llm.temperature,
            )
            answer = active_llm.generate_answer(
                question=question,
                context=context,
            )
            llm_elapsed = time.perf_counter() - llm_start
        finally:
            if acquired:
                self.request_queue.release_turn(job_id)
            else:
                self.request_queue.cancel_waiting(job_id)

        normalized = answer.strip().lower()
        if len(normalized) <= 240 and any(phrase in normalized for phrase in _NOT_FOUND_PHRASES):
            logger.info(
                "[RAG 5/5] LLM found no answer in context | doc_id=%s | status=not_found | cited_pages=[] | llm_time=%.2fs | total_time=%.2fs",
                document_id,
                llm_elapsed,
                time.perf_counter() - rag_start,
            )
            return ChatResponse(
                answer=answer,
                sources=[],
                status="not_found",
            )

        sources = self._deduplicate_sources(retrieval.matches)
        cited_pages = [src.page_number for src in sources]
        logger.info(
            "[RAG 5/5] Grounded answer generated | doc_id=%s | status=success | cited_pages=%s | llm_time=%.2fs | total_time=%.2fs",
            document_id,
            cited_pages,
            llm_elapsed,
            time.perf_counter() - rag_start,
        )

        return ChatResponse(
            answer=answer,
            sources=sources,
            status="success",
        )

    def stream_question(
        self,
        document_id: str,
        question: str,
        llm_config: Optional[LLMConfig] = None,
    ) -> Iterator[str]:
        """Stream NDJSON events (tokens and final deduplicated sources) for a question."""
        rag_start = time.perf_counter()
        active_llm = self._resolve_llm_service(llm_config)

        logger.info(
            "[RAG STREAM 1/5] Embedding query & searching ChromaDB | doc_id=%s | top_k=%d | threshold=%.2f",
            document_id,
            self.retrieval_service.top_k,
            self.retrieval_service.relevance_threshold,
        )
        retrieval_start = time.perf_counter()
        retrieval = self.retrieval_service.retrieve(
            question=question,
            document_id=document_id,
        )
        retrieval_elapsed = time.perf_counter() - retrieval_start

        if not retrieval.has_relevant_context or not retrieval.matches:
            logger.info(
                "[RAG STREAM 2/5] Relevance check FAILED | doc_id=%s | best_score=%.4f < threshold=%.2f | skipping LLM | total_time=%.2fs",
                document_id,
                retrieval.best_score,
                self.retrieval_service.relevance_threshold,
                time.perf_counter() - rag_start,
            )
            yield json.dumps({"type": "token", "content": NOT_FOUND_MESSAGE}) + "\n"
            yield json.dumps({"type": "done", "status": "not_found", "sources": []}) + "\n"
            return

        matched_summary = [
            f"p{m.page_number}:{m.relevance_score:.3f}" for m in retrieval.matches
        ]
        logger.info(
            "[RAG STREAM 2/5] Relevance check PASSED | doc_id=%s | kept=%d chunks (%s) | best_score=%.4f | time=%.2fs",
            document_id,
            len(retrieval.matches),
            ", ".join(matched_summary),
            retrieval.best_score,
            retrieval_elapsed,
        )

        context = self._prepare_context(retrieval.matches)
        logger.info(
            "[RAG STREAM 3/5] Prepared grounded context | doc_id=%s | context_chars=%d",
            document_id,
            len(context),
        )

        job_id = uuid.uuid4().hex[:8]
        q_snapshot = self.request_queue.status()
        if q_snapshot.active > 0 or q_snapshot.pending > 0:
            est_pos = q_snapshot.active + q_snapshot.pending
            yield (
                json.dumps(
                    {
                        "type": "queue",
                        "position": est_pos,
                        "message": f"Queued at position #{est_pos} — waiting for local LLM...",
                    }
                )
                + "\n"
            )

        acquired = False
        collected_tokens: list[str] = []
        llm_start = 0.0
        try:
            self.request_queue.acquire_turn(job_id)
            acquired = True

            yield (
                json.dumps(
                    {
                        "type": "queue",
                        "position": 0,
                        "message": f"Processing with {active_llm.provider} ({active_llm.model})...",
                    }
                )
                + "\n"
            )

            llm_start = time.perf_counter()
            logger.info(
                "[RAG STREAM 4/5] Streaming from LLM | job=%s | provider=%s | model=%s | temp=%.2f",
                job_id,
                active_llm.provider,
                active_llm.model,
                active_llm.temperature,
            )

            for token in active_llm.stream_answer(
                question=question,
                context=context,
            ):
                collected_tokens.append(token)
                yield json.dumps({"type": "token", "content": token}) + "\n"
        except LLMServiceError as exc:
            logger.warning("[RAG STREAM] LLM stream error: %s", exc)
            yield json.dumps({"type": "error", "detail": str(exc)}) + "\n"
            return
        except Exception as exc:
            logger.warning("[RAG STREAM] Queue or stream error: %s", exc)
            yield json.dumps({"type": "error", "detail": str(exc)}) + "\n"
            return
        finally:
            if acquired:
                self.request_queue.release_turn(job_id)
            else:
                self.request_queue.cancel_waiting(job_id)

        full_answer = "".join(collected_tokens).strip()
        llm_elapsed = time.perf_counter() - llm_start
        normalized = full_answer.lower()

        if len(normalized) <= 240 and any(
            phrase in normalized for phrase in _NOT_FOUND_PHRASES
        ):
            logger.info(
                "[RAG STREAM 5/5] LLM found no answer in context | doc_id=%s | status=not_found | cited_pages=[] | llm_time=%.2fs | total_time=%.2fs",
                document_id,
                llm_elapsed,
                time.perf_counter() - rag_start,
            )
            yield json.dumps({"type": "done", "status": "not_found", "sources": []}) + "\n"
            return

        sources = self._deduplicate_sources(retrieval.matches)
        cited_pages = [src.page_number for src in sources]
        logger.info(
            "[RAG STREAM 5/5] Stream completed | doc_id=%s | status=success | cited_pages=%s | llm_time=%.2fs | total_time=%.2fs",
            document_id,
            cited_pages,
            llm_elapsed,
            time.perf_counter() - rag_start,
        )
        yield (
            json.dumps(
                {
                    "type": "done",
                    "status": "success",
                    "sources": [src.model_dump() for src in sources],
                }
            )
            + "\n"
        )

