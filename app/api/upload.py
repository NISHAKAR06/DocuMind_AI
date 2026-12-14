"""PDF document upload and ingestion endpoint."""

import logging
import uuid
from datetime import datetime, timezone
from pathlib import Path
from fastapi import APIRouter, Depends, File, HTTPException, UploadFile, status
from fastapi.responses import JSONResponse

from app.core.dependencies import ServiceContainer, get_services
from app.schemas.chat_schema import DocumentMetadata, UploadResponse
from app.services.document_registry import compute_sha256
from app.services.embedding_service import EmbeddingError
from app.services.pdf_processor import PDFProcessingError
from app.services.vector_store import VectorStoreError
from app.utils.validators import ValidationError, validate_pdf_upload

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api", tags=["Upload"])


@router.post(
    "/upload",
    response_model=UploadResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Upload and index a PDF document",
)
async def upload_document(
    file: UploadFile = File(...),
    services: ServiceContainer = Depends(get_services),
) -> UploadResponse:
    """Validate, store, extract, chunk, embed, and index an uploaded PDF."""
    content = await file.read()

    try:
        safe_filename = validate_pdf_upload(
            filename=file.filename,
            content_type=file.content_type,
            content=content,
            max_file_size_bytes=services.settings.max_file_size_bytes,
        )
    except ValidationError as exc:
        logger.warning("[INGEST 1/6] Validation rejected '%s': %s", file.filename, exc)
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc

    size_mb = len(content) / (1024 * 1024)
    logger.info(
        "[INGEST 1/6] Validated PDF '%s' (%.2f MB)",
        safe_filename,
        size_mb,
    )

    file_hash = compute_sha256(content)
    existing = services.document_registry.find_by_hash(
        file_hash=file_hash,
        upload_dir=services.settings.upload_dir,
    )
    if (
        existing is not None
        and services.vector_store.count_document_chunks(existing.document_id) > 0
    ):
        logger.info(
            "[INGEST 2/6] Duplicate file detected (sha256=%s...) -> reusing doc_id=%s ('%s')",
            file_hash[:12],
            existing.document_id,
            existing.filename,
        )
        duplicate_response = UploadResponse(
            document_id=existing.document_id,
            filename=existing.filename,
            total_pages=existing.total_pages,
            total_chunks=existing.total_chunks,
            status="already_exists",
            duplicate=True,
            message=f"Document '{existing.filename}' is already uploaded and indexed.",
        )
        return JSONResponse(
            status_code=status.HTTP_200_OK,
            content=duplicate_response.model_dump(),
        )

    document_id = str(uuid.uuid4())
    stored_filename = f"{document_id}_{safe_filename}"
    saved_path: Path = services.settings.upload_dir / stored_filename
    logger.info(
        "[INGEST 2/6] New unique PDF (sha256=%s...) -> assigned doc_id=%s",
        file_hash[:12],
        document_id,
    )

    try:
        services.settings.upload_dir.mkdir(parents=True, exist_ok=True)
        saved_path.write_bytes(content)

        total_pages, total_chunks = services.rag_pipeline.ingest_document(
            document_id=document_id,
            file_path=saved_path,
        )

        metadata = DocumentMetadata(
            document_id=document_id,
            filename=safe_filename,
            stored_filename=stored_filename,
            file_size_bytes=len(content),
            total_pages=total_pages,
            total_chunks=total_chunks,
            status="processed",
            uploaded_at=datetime.now(timezone.utc).isoformat(),
            file_hash=file_hash,
        )
        services.document_registry.register(metadata)

        logger.info(
            "Processed document_id=%s pages=%d chunks=%d",
            document_id,
            total_pages,
            total_chunks,
        )
        return UploadResponse(
            document_id=document_id,
            filename=safe_filename,
            total_pages=total_pages,
            total_chunks=total_chunks,
            status="processed",
            duplicate=False,
            message=f"Document '{safe_filename}' processed and indexed.",
        )

    except PDFProcessingError as exc:
        _cleanup_failed_upload(services, document_id, saved_path)
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc
    except (EmbeddingError, VectorStoreError) as exc:
        _cleanup_failed_upload(services, document_id, saved_path)
        logger.exception("Indexing error for document_id=%s", document_id)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to index document: {exc}",
        ) from exc
    except Exception as exc:
        _cleanup_failed_upload(services, document_id, saved_path)
        logger.exception("Unexpected upload failure for document_id=%s", document_id)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="An unexpected error occurred while processing the PDF.",
        ) from exc


def _cleanup_failed_upload(
    services: ServiceContainer,
    document_id: str,
    saved_path: Path,
) -> None:
    """Clean up temporary uploaded file and partial vectors if ingestion fails."""
    try:
        if saved_path.exists():
            saved_path.unlink(missing_ok=True)
    except OSError:
        logger.warning("Failed to remove temporary file for document_id=%s", document_id)

    try:
        services.vector_store.delete_document(document_id)
    except Exception:
        logger.warning("Failed to clean up vectors for failed document_id=%s", document_id)

