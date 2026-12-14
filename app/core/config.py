"""Centralized application configuration using Pydantic Settings."""

from functools import lru_cache
from pathlib import Path
from pydantic import Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings loaded from environment variables and .env file."""

    APP_NAME: str = "DocuMind AI"
    APP_VERSION: str = "1.0.0"
    APP_DESCRIPTION: str = "Intelligent Document Question Answering System powered by local RAG."

    # Local Ollama LLM Configuration
    OLLAMA_BASE_URL: str = Field(
        default="http://127.0.0.1:11434",
        description="Base URL of local Ollama server",
    )
    OLLAMA_MODEL: str = Field(
        default="qwen2.5-coder:7b",
        description="Local Ollama model name",
    )
    LLM_TEMPERATURE: float = Field(default=0.2, ge=0.0, le=2.0)
    LLM_TIMEOUT: float = Field(default=120.0, gt=0.0)

    # Embedding Configuration
    EMBEDDING_MODEL: str = Field(
        default="BAAI/bge-small-en-v1.5",
        description="FastEmbed model identifier",
    )

    # Persistence Paths
    CHROMA_PATH: str = Field(default="data/chroma_db", description="ChromaDB persistence directory")
    UPLOAD_PATH: str = Field(default="data/uploads", description="Uploaded PDF storage directory")

    # Chunking & Retrieval Parameters
    CHUNK_SIZE: int = Field(default=700, ge=50, le=4000)
    CHUNK_OVERLAP: int = Field(default=100, ge=0, le=1000)
    TOP_K: int = Field(default=4, ge=1, le=20)
    RELEVANCE_THRESHOLD: float = Field(default=0.55, ge=0.0, le=1.0)

    # Upload & Queue Constraints
    MAX_FILE_SIZE_MB: int = Field(default=20, ge=1, le=200)
    MAX_QUEUE_SIZE: int = Field(default=20, ge=1, le=200)

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=True,
        extra="ignore",
    )

    @model_validator(mode="after")
    def validate_chunk_settings(self) -> "Settings":
        """Ensure chunk overlap is strictly smaller than chunk size."""
        if self.CHUNK_OVERLAP >= self.CHUNK_SIZE:
            raise ValueError("CHUNK_OVERLAP must be less than CHUNK_SIZE.")
        return self

    @property
    def upload_dir(self) -> Path:
        """Return resolved upload directory path."""
        return Path(self.UPLOAD_PATH)

    @property
    def chroma_dir(self) -> Path:
        """Return resolved ChromaDB directory path."""
        return Path(self.CHROMA_PATH)

    @property
    def metadata_file(self) -> Path:
        """Return path for persisted document metadata registry."""
        return self.upload_dir.parent / "documents_metadata.json"

    @property
    def max_file_size_bytes(self) -> int:
        """Return maximum allowed upload size in bytes."""
        return self.MAX_FILE_SIZE_MB * 1024 * 1024

    def ensure_directories(self) -> None:
        """Ensure required data directories exist on disk."""
        self.upload_dir.mkdir(parents=True, exist_ok=True)
        self.chroma_dir.mkdir(parents=True, exist_ok=True)
        self.metadata_file.parent.mkdir(parents=True, exist_ok=True)


@lru_cache
def get_settings() -> Settings:
    """Return cached application settings instance."""
    settings = Settings()
    settings.ensure_directories()
    return settings
