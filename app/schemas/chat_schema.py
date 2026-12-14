"""Pydantic request and response schemas for DocuMind AI API."""

from typing import Optional
from pydantic import BaseModel, Field, field_validator


class AppInfoResponse(BaseModel):
    """Application root metadata response."""

    name: str
    description: str
    version: str
    docs_url: str = "/docs"
    health_url: str = "/health"


class HealthResponse(BaseModel):
    """Application health check response."""

    status: str
    app_name: str
    version: str
    embedding_model: str
    llm_model: str
    ollama_connected: bool
    model_available: bool


class UploadResponse(BaseModel):
    """Response returned after successful PDF upload and indexing."""

    document_id: str
    filename: str
    total_pages: int
    total_chunks: int
    status: str = "processed"
    duplicate: bool = False
    message: Optional[str] = None


class ChatRequest(BaseModel):
    """Request payload for asking a question against an uploaded document."""

    document_id: str = Field(..., min_length=1, description="Target uploaded document ID")
    question: str = Field(..., min_length=1, max_length=2000, description="User question")

    @field_validator("document_id", "question")
    @classmethod
    def strip_and_validate_non_empty(cls, value: str) -> str:
        """Ensure string fields are non-empty after trimming whitespace."""
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Field must not be empty or whitespace only.")
        return cleaned


class SourceReference(BaseModel):
    """Source page citation with optional similarity relevance score."""

    page_number: int = Field(..., ge=1)
    relevance_score: Optional[float] = Field(default=None, ge=0.0, le=1.0)


class ChatResponse(BaseModel):
    """Structured answer response with deduplicated page references."""

    answer: str
    sources: list[SourceReference] = Field(default_factory=list)
    status: str = "success"


class DocumentMetadata(BaseModel):
    """Metadata record for an uploaded and indexed PDF document."""

    document_id: str
    filename: str
    stored_filename: str
    file_size_bytes: int
    total_pages: int
    total_chunks: int
    status: str
    uploaded_at: str
    file_hash: str = ""


class DocumentListResponse(BaseModel):
    """List of uploaded documents."""

    documents: list[DocumentMetadata]
    total: int


class DeleteDocumentResponse(BaseModel):
    """Confirmation returned after deleting a document and its vectors."""

    document_id: str
    filename: str
    status: str = "deleted"
    message: str


class QueueStatusResponse(BaseModel):
    """Snapshot of the local LLM FIFO request queue."""

    active: int
    pending: int
    max_queue_size: int
    total_processed: int

