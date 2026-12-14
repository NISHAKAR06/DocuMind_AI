"""Application service container and FastAPI dependency helpers."""

from dataclasses import dataclass
from fastapi import Request

from app.core.config import Settings
from app.services.document_registry import DocumentRegistry
from app.services.embedding_service import EmbeddingService
from app.services.llm_service import LLMService
from app.services.pdf_processor import PDFProcessor
from app.services.rag_pipeline import RAGPipeline
from app.services.request_queue import LLMRequestQueue
from app.services.retrieval_service import RetrievalService
from app.services.text_splitter import TextSplitterService
from app.services.vector_store import VectorStoreService


@dataclass
class ServiceContainer:
    """Holds singleton service instances bound to application settings."""

    settings: Settings
    pdf_processor: PDFProcessor
    text_splitter: TextSplitterService
    embedding_service: EmbeddingService
    vector_store: VectorStoreService
    retrieval_service: RetrievalService
    llm_service: LLMService
    request_queue: LLMRequestQueue
    rag_pipeline: RAGPipeline
    document_registry: DocumentRegistry


def build_service_container(settings: Settings) -> ServiceContainer:
    """Construct and wire all application services from Settings."""
    settings.ensure_directories()

    pdf_processor = PDFProcessor()
    text_splitter = TextSplitterService(
        chunk_size=settings.CHUNK_SIZE,
        chunk_overlap=settings.CHUNK_OVERLAP,
    )
    embedding_service = EmbeddingService(model_name=settings.EMBEDDING_MODEL)
    vector_store = VectorStoreService(persist_path=settings.chroma_dir)
    retrieval_service = RetrievalService(
        embedding_service=embedding_service,
        vector_store=vector_store,
        top_k=settings.TOP_K,
        relevance_threshold=settings.RELEVANCE_THRESHOLD,
    )
    llm_service = LLMService(
        base_url=settings.OLLAMA_BASE_URL,
        model=settings.OLLAMA_MODEL,
        temperature=settings.LLM_TEMPERATURE,
        timeout=settings.LLM_TIMEOUT,
    )
    request_queue = LLMRequestQueue(max_queue_size=settings.MAX_QUEUE_SIZE)
    rag_pipeline = RAGPipeline(
        pdf_processor=pdf_processor,
        text_splitter=text_splitter,
        embedding_service=embedding_service,
        vector_store=vector_store,
        retrieval_service=retrieval_service,
        llm_service=llm_service,
        request_queue=request_queue,
    )
    document_registry = DocumentRegistry(metadata_file=settings.metadata_file)

    return ServiceContainer(
        settings=settings,
        pdf_processor=pdf_processor,
        text_splitter=text_splitter,
        embedding_service=embedding_service,
        vector_store=vector_store,
        retrieval_service=retrieval_service,
        llm_service=llm_service,
        request_queue=request_queue,
        rag_pipeline=rag_pipeline,
        document_registry=document_registry,
    )


def get_services(request: Request) -> ServiceContainer:
    """FastAPI dependency returning the initialized ServiceContainer."""
    return request.app.state.services
