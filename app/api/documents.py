"""Document listing, inspection, and deletion endpoints."""

import logging
from pathlib import Path
from fastapi import APIRouter, Depends, HTTPException, status

from app.core.dependencies import ServiceContainer, get_services
from app.schemas.chat_schema import (
    DeleteDocumentResponse,
    DocumentListResponse,
    DocumentMetadata,
)
from app.services.vector_store import VectorStoreError

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api", tags=["Documents"])


@router.get(
    "/documents",
    response_model=DocumentListResponse,
    status_code=status.HTTP_200_OK,
    summary="List all uploaded documents",
)
def list_documents(
    services: ServiceContainer = Depends(get_services),
) -> DocumentListResponse:
    """Return metadata for all uploaded and processed documents."""
    docs = services.document_registry.list_all()
    return DocumentListResponse(documents=docs, total=len(docs))


@router.get(
    "/documents/{document_id}",
    response_model=DocumentMetadata,
    status_code=status.HTTP_200_OK,
    summary="Get metadata for a specific document",
)
def get_document(
    document_id: str,
    services: ServiceContainer = Depends(get_services),
) -> DocumentMetadata:
    """Return metadata details for a single uploaded document."""
    doc = services.document_registry.get(document_id)
    if doc is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Document '{document_id}' was not found.",
        )
    return doc


@router.delete(
    "/documents/{document_id}",
    response_model=DeleteDocumentResponse,
    status_code=status.HTTP_200_OK,
    summary="Delete a document, its vectors, and its stored file",
)
def delete_document(
    document_id: str,
    services: ServiceContainer = Depends(get_services),
) -> DeleteDocumentResponse:
    """Delete document vectors from ChromaDB, remove the PDF file, and clear metadata."""
    existing = services.document_registry.get(document_id)
    if existing is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Document '{document_id}' was not found.",
        )

    try:
        deleted_vectors = services.vector_store.delete_document(document_id)
    except VectorStoreError as exc:
        logger.exception("Vector deletion failed for document_id=%s", document_id)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to delete document vectors: {exc}",
        ) from exc

    file_path: Path = services.settings.upload_dir / existing.stored_filename
    try:
        if file_path.exists():
            file_path.unlink(missing_ok=True)
    except OSError as exc:
        logger.warning("Could not delete stored file for document_id=%s: %s", document_id, exc)

    services.document_registry.delete(document_id)
    logger.info(
        "[DELETE] Removed '%s' (doc_id=%s) | deleted_vectors=%d | cleared PDF file & metadata",
        existing.filename,
        document_id,
        deleted_vectors,
    )

    return DeleteDocumentResponse(
        document_id=document_id,
        filename=existing.filename,
        status="deleted",
        message=f"Document '{existing.filename}' and all associated vectors were deleted.",
    )

