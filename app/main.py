"""FastAPI application entry point for DocuMind AI."""

import logging
from contextlib import asynccontextmanager
from typing import Optional
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.api.chat import router as chat_router
from app.api.documents import router as documents_router
from app.api.upload import router as upload_router
from app.core.config import Settings, get_settings
from app.core.dependencies import build_service_container
from app.schemas.chat_schema import AppInfoResponse, HealthResponse

def _configure_logging() -> None:
    """Configure clean, non-duplicated terminal logging for DocuMind AI."""
    app_logger = logging.getLogger("app")
    app_logger.setLevel(logging.INFO)
    app_logger.propagate = False
    if not app_logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(
            logging.Formatter(
                fmt="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
                datefmt="%H:%M:%S",
            )
        )
        app_logger.addHandler(handler)


_configure_logging()
logger = logging.getLogger("app.main")


def create_app(custom_settings: Optional[Settings] = None) -> FastAPI:
    """Create and configure the FastAPI application instance."""
    settings = custom_settings or get_settings()

    @asynccontextmanager
    async def lifespan(application: FastAPI):
        logger.info("============================================================")
        logger.info("Starting %s v%s", settings.APP_NAME, settings.APP_VERSION)
        services = build_service_container(settings)
        application.state.services = services
        existing_docs = len(services.document_registry.list_all())
        logger.info(
            "[INIT] Chunking: size=%d tokens, overlap=%d tokens",
            settings.CHUNK_SIZE,
            settings.CHUNK_OVERLAP,
        )
        logger.info("[INIT] Embeddings: FastEmbed (%s)", settings.EMBEDDING_MODEL)
        logger.info(
            "[INIT] VectorDB: ChromaDB PersistentClient (%s) | indexed_docs=%d",
            settings.chroma_dir,
            existing_docs,
        )
        logger.info(
            "[INIT] Retrieval: top_k=%d, relevance_threshold=%.2f",
            settings.TOP_K,
            settings.RELEVANCE_THRESHOLD,
        )
        ollama_connected, model_available = services.llm_service.check_health()
        logger.info(
            "[INIT] LLM: Local Ollama (%s) | model=%s | temp=%.2f | connected=%s | model_ready=%s",
            settings.OLLAMA_BASE_URL,
            settings.OLLAMA_MODEL,
            settings.LLM_TEMPERATURE,
            ollama_connected,
            model_available,
        )
        logger.info("DocuMind AI backend ready. Swagger UI: http://127.0.0.1:8000/docs")
        logger.info("============================================================")
        yield
        logger.info("Shutting down %s.", settings.APP_NAME)

    application = FastAPI(
        title=settings.APP_NAME,
        description=settings.APP_DESCRIPTION,
        version=settings.APP_VERSION,
        lifespan=lifespan,
    )

    application.add_middleware(
        CORSMiddleware,
        allow_origins=[
            "http://localhost:8501",
            "http://127.0.0.1:8501",
        ],
        allow_credentials=False,
        allow_methods=["GET", "POST", "DELETE"],
        allow_headers=["*"],
    )

    @application.exception_handler(Exception)
    async def unhandled_exception_handler(request: Request, exc: Exception) -> JSONResponse:
        logger.exception("Unhandled error on %s %s", request.method, request.url.path)
        return JSONResponse(
            status_code=500,
            content={"detail": "An internal server error occurred."},
        )

    @application.get("/", response_model=AppInfoResponse, tags=["System"])
    def read_root() -> AppInfoResponse:
        """Return application metadata and useful links."""
        return AppInfoResponse(
            name=settings.APP_NAME,
            description=settings.APP_DESCRIPTION,
            version=settings.APP_VERSION,
        )

    @application.get("/health", response_model=HealthResponse, tags=["System"])
    def health_check(request: Request) -> HealthResponse:
        """Return service health and local Ollama model readiness."""
        services = request.app.state.services
        ollama_connected, model_available = services.llm_service.check_health()
        return HealthResponse(
            status="healthy",
            app_name=settings.APP_NAME,
            version=settings.APP_VERSION,
            embedding_model=settings.EMBEDDING_MODEL,
            llm_model=settings.OLLAMA_MODEL,
            ollama_connected=ollama_connected,
            model_available=model_available,
        )

    application.include_router(upload_router)
    application.include_router(chat_router)
    application.include_router(documents_router)

    return application


app = create_app()

