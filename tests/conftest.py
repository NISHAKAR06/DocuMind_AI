"""Shared Pytest fixtures and synthetic PDF generators for DocuMind AI tests."""

import json
from pathlib import Path
import httpx
import pymupdf
import pytest
from fastapi.testclient import TestClient

from app.core.config import Settings
from app.main import create_app
from app.services.embedding_service import EmbeddingService


def build_sample_pdf_bytes(pages_text: list[str], encrypt_password: str | None = None) -> bytes:
    """Create a valid PDF in memory with one page per entry in pages_text."""
    doc = pymupdf.open()
    text_box = pymupdf.Rect(40, 40, 555, 800)
    for text in pages_text:
        page = doc.new_page()
        if text:
            remaining = page.insert_textbox(text_box, text, fontsize=8)
            if remaining < 0:
                raise ValueError("Sample page text overflowed test PDF page bounds.")
    if encrypt_password:
        perm = pymupdf.PDF_PERM_PRINT
        data = doc.tobytes(
            encryption=pymupdf.PDF_ENCRYPT_AES_256,
            owner_pw=encrypt_password,
            user_pw=encrypt_password,
            permissions=perm,
        )
    else:
        data = doc.tobytes()
    doc.close()
    return data


def build_blank_pdf_bytes(num_pages: int = 2) -> bytes:
    """Create a PDF containing blank pages with no extractable text."""
    doc = pymupdf.open()
    for _ in range(num_pages):
        doc.new_page()
    data = doc.tobytes()
    doc.close()
    return data


def make_mock_ollama_client(
    reply_text: str = "Mocked grounded answer.",
    model_name: str = "qwen2.5-coder:7b",
    timeout_error: bool = False,
    connect_error: bool = False,
    available_models: list[str] | None = None,
    recorded_payloads: list[dict] | None = None,
) -> httpx.Client:
    """Create a mocked httpx.Client simulating local Ollama /api/tags and /api/chat."""
    models = available_models if available_models is not None else [model_name]

    def handler(request: httpx.Request) -> httpx.Response:
        if connect_error:
            raise httpx.ConnectError("Connection refused", request=request)

        if request.url.path == "/api/tags":
            return httpx.Response(
                200,
                json={"models": [{"name": name} for name in models]},
            )

        if request.url.path == "/api/chat":
            if timeout_error:
                raise httpx.ReadTimeout("Ollama timed out", request=request)

            body = json.loads(request.content.decode("utf-8"))
            if recorded_payloads is not None:
                recorded_payloads.append(body)

            if body.get("stream"):
                words = reply_text.split(" ")
                lines = []
                for idx, word in enumerate(words):
                    token = word if idx == 0 else f" {word}"
                    lines.append(
                        json.dumps({"message": {"content": token}, "done": False})
                    )
                lines.append(json.dumps({"message": {"content": ""}, "done": True}))
                stream_bytes = ("\n".join(lines) + "\n").encode("utf-8")
                return httpx.Response(
                    200,
                    content=stream_bytes,
                    headers={"content-type": "application/x-ndjson"},
                )

            return httpx.Response(
                200,
                json={"message": {"role": "assistant", "content": reply_text}, "done": True},
            )

        return httpx.Response(404, json={"error": "not found"})

    transport = httpx.MockTransport(handler)
    return httpx.Client(base_url="http://127.0.0.1:11434", transport=transport)


@pytest.fixture(scope="session")
def shared_embedding_service() -> EmbeddingService:
    """Load BAAI/bge-small-en-v1.5 once per test session."""
    service = EmbeddingService(model_name="BAAI/bge-small-en-v1.5")
    service.embed_query("warmup")
    return service


@pytest.fixture()
def test_settings(tmp_path: Path) -> Settings:
    """Provide isolated temporary storage paths per test."""
    return Settings(
        OLLAMA_BASE_URL="http://127.0.0.1:11434",
        OLLAMA_MODEL="qwen2.5-coder:7b",
        EMBEDDING_MODEL="BAAI/bge-small-en-v1.5",
        CHROMA_PATH=str(tmp_path / "chroma_db"),
        UPLOAD_PATH=str(tmp_path / "uploads"),
        CHUNK_SIZE=700,
        CHUNK_OVERLAP=100,
        TOP_K=4,
        RELEVANCE_THRESHOLD=0.55,
        MAX_FILE_SIZE_MB=5,
    )


@pytest.fixture()
def api_client(test_settings: Settings, shared_embedding_service: EmbeddingService):
    """Provide a FastAPI TestClient wired with isolated storage and mocked Ollama."""
    app = create_app(test_settings)
    with TestClient(app) as client:
        services = app.state.services
        services.embedding_service = shared_embedding_service
        services.retrieval_service.embedding_service = shared_embedding_service
        services.rag_pipeline.embedding_service = shared_embedding_service
        services.llm_service._client = make_mock_ollama_client(
            "Machine learning is a subset of artificial intelligence that learns patterns from data."
        )
        yield client, app
