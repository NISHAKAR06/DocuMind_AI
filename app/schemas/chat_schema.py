"""Pydantic request and response schemas for DocuMind AI API."""

from typing import Literal, Optional
from urllib.parse import urlparse
from pydantic import BaseModel, Field, field_validator, model_validator

LLMProvider = Literal[
    "ollama",
    "openai",
    "openai_compatible",
    "gemini",
    "anthropic",
    "groq",
    "openrouter",
    "deepseek",
    "mistral",
]

CLOUD_KEY_REQUIRED_PROVIDERS = frozenset(
    {"openai", "gemini", "anthropic", "groq", "openrouter", "deepseek", "mistral"}
)


class LLMConfig(BaseModel):
    """Ephemeral per-request LLM API configuration (never persisted or logged)."""

    provider: LLMProvider = Field(
        default="ollama",
        description="LLM provider or OpenAI-compatible preset",
    )
    api_key: Optional[str] = Field(
        default=None,
        repr=False,
        description="Transient API key for the selected provider (never stored)",
    )
    base_url: Optional[str] = Field(
        default=None,
        description="Optional provider base URL override",
    )
    model: Optional[str] = Field(
        default=None,
        description="Model identifier for the selected provider",
    )
    temperature: Optional[float] = Field(
        default=None,
        ge=0.0,
        le=2.0,
        description="Optional sampling temperature override",
    )

    @field_validator("api_key", "base_url", "model", mode="before")
    @classmethod
    def normalize_optional_strings(cls, value: Optional[str]) -> Optional[str]:
        """Trim optional strings and convert blank values to None."""
        if value is None:
            return None
        cleaned = str(value).strip()
        return cleaned or None

    @field_validator("base_url")
    @classmethod
    def validate_base_url(cls, value: Optional[str]) -> Optional[str]:
        """Ensure provided base_url is a valid HTTP(S) URL without trailing slash."""
        if value is None:
            return None
        parsed = urlparse(value)
        if parsed.scheme not in {"http", "https"} or not parsed.netloc:
            raise ValueError("base_url must be a valid http:// or https:// URL.")
        return value.rstrip("/")

    @model_validator(mode="after")
    def validate_provider_requirements(self) -> "LLMConfig":
        """Enforce required credentials for cloud API providers."""
        if self.provider in CLOUD_KEY_REQUIRED_PROVIDERS and not self.api_key:
            raise ValueError(f"API key is required for {self.provider}.")
        if (
            self.provider == "openai_compatible"
            and not self.api_key
            and (not self.base_url or "api.openai.com" in self.base_url.lower())
        ):
            raise ValueError("API key is required when using the OpenAI API.")
        return self


class LLMTestRequest(BaseModel):
    """Ephemeral request payload to verify transient LLM API connectivity."""

    llm_config: LLMConfig


class LLMTestResponse(BaseModel):
    """Result of testing an ephemeral LLM API configuration."""

    connected: bool
    model_available: bool
    provider: str
    model: str
    message: str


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
    llm_config: Optional[LLMConfig] = Field(
        default=None,
        description="Optional ephemeral per-request LLM API configuration (never stored)",
    )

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

