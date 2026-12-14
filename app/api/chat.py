"""Document question-answering chat endpoints (synchronous, streaming, and queue status)."""

import logging
from fastapi import APIRouter, Depends, HTTPException, status
from fastapi.responses import StreamingResponse

from app.core.dependencies import ServiceContainer, get_services
from app.schemas.chat_schema import ChatRequest, ChatResponse, QueueStatusResponse
from app.services.embedding_service import EmbeddingError
from app.services.llm_service import LLMServiceError
from app.services.request_queue import QueueFullError
from app.services.vector_store import VectorStoreError

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api", tags=["Chat"])


@router.get(
    "/chat/queue",
    response_model=QueueStatusResponse,
    status_code=status.HTTP_200_OK,
    summary="Inspect local LLM request queue status",
)
def get_chat_queue_status(
    services: ServiceContainer = Depends(get_services),
) -> QueueStatusResponse:
    """Return active and pending counts for the local LLM FIFO queue."""
    q = services.request_queue.status()
    return QueueStatusResponse(
        active=q.active,
        pending=q.pending,
        max_queue_size=q.max_queue_size,
        total_processed=q.total_processed,
    )


@router.post(
    "/chat",
    response_model=ChatResponse,
    status_code=status.HTTP_200_OK,
    summary="Ask a question about an uploaded PDF document",
)
def chat_with_document(
    payload: ChatRequest,
    services: ServiceContainer = Depends(get_services),
) -> ChatResponse:
    """Retrieve relevant chunks for a document and generate a grounded answer."""
    document = services.document_registry.get(payload.document_id)
    if document is None:
        logger.warning("[RAG] Rejected query: unknown document_id=%s", payload.document_id)
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Document '{payload.document_id}' was not found.",
        )

    logger.info(
        "[RAG] Query received | file='%s' | doc_id=%s | question_chars=%d",
        document.filename,
        payload.document_id,
        len(payload.question),
    )

    try:
        return services.rag_pipeline.answer_question(
            document_id=payload.document_id,
            question=payload.question,
        )
    except QueueFullError as exc:
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail=str(exc),
        ) from exc
    except LLMServiceError as exc:
        logger.warning("LLM service failure for document_id=%s: %s", payload.document_id, exc)
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc
    except (EmbeddingError, VectorStoreError, ValueError) as exc:
        logger.warning("Retrieval error for document_id=%s: %s", payload.document_id, exc)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to retrieve document context: {exc}",
        ) from exc
    except Exception as exc:
        logger.exception("Unexpected chat error for document_id=%s", payload.document_id)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="An unexpected error occurred while generating the answer.",
        ) from exc


@router.post(
    "/chat/stream",
    status_code=status.HTTP_200_OK,
    summary="Stream grounded answer tokens for a document question (NDJSON)",
)
def stream_chat_with_document(
    payload: ChatRequest,
    services: ServiceContainer = Depends(get_services),
) -> StreamingResponse:
    """Stream queue status, answer tokens in real time, and source citations."""
    document = services.document_registry.get(payload.document_id)
    if document is None:
        logger.warning(
            "[RAG STREAM] Rejected query: unknown document_id=%s", payload.document_id
        )
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Document '{payload.document_id}' was not found.",
        )

    logger.info(
        "[RAG STREAM] Query received | file='%s' | doc_id=%s | question_chars=%d",
        document.filename,
        payload.document_id,
        len(payload.question),
    )

    return StreamingResponse(
        services.rag_pipeline.stream_question(
            document_id=payload.document_id,
            question=payload.question,
        ),
        media_type="application/x-ndjson",
    )
