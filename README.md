# DocuMind AI — Intelligent Document Question Answering System

  DocuMind AI is a full-stack Retrieval-Augmented Generation (RAG) web application that lets users upload PDF documents and ask natural-language questions grounded strictly in the uploaded document's content, complete with page-level source citations.

Built with Python 3.12, FastAPI, PyMuPDF, LangChain Text Splitters, FastEmbed (`BAAI/bge-small-en-v1.5`), ChromaDB (`PersistentClient`), local Ollama (`qwen2.5-coder:7b`), and Streamlit.

---

## Problem Statement

Large language models on their own do not have access to private PDF documents, and feeding entire documents into an LLM prompt is expensive, slow, and prone to context-window limits and hallucinations. DocuMind AI solves this by indexing uploaded PDFs into local vector embeddings and retrieving only the most relevant document passages per query—strictly scoped to the selected document—before generating a grounded response with page references.

---

## Key Features

- **PDF Upload & Validation**: Validates file extension, MIME type, file size, and `%PDF-` file signature; rejects empty, corrupted, encrypted, and image-only/scanned PDFs with clear error messages.
- **Page-Preserving Extraction & Chunking**: Extracts text page by page via PyMuPDF and splits each page independently using `RecursiveCharacterTextSplitter` (700 tokens, 100-token overlap) so page metadata never leaks across pages.
- **Local Dense Embeddings**: Generates 384-dimensional embeddings once per model lifecycle using FastEmbed (`BAAI/bge-small-en-v1.5`).
- **Persistent Vector Storage & Document Isolation**: Persists vectors locally in ChromaDB using cosine similarity (`hnsw:space: cosine`). Every retrieval query filters strictly by `document_id`.
- **Relevance-Gated RAG Pipeline**: Filters out low-similarity chunks below `RELEVANCE_THRESHOLD` and skips LLM generation when no relevant context exists.
- **Prompt Injection Defense & Grounded Generation**: Wraps retrieved passages inside untrusted data delimiters and instructs the local Ollama model (`temperature=0.2`) to answer exclusively from supplied excerpts.
- **GPT-Style Streaming Responses**: Streams answer tokens in real time from Ollama through FastAPI (`POST /api/chat/stream`) to Streamlit (`st.write_stream`).
- **Duplicate File Handling**: Computes SHA-256 hashes on uploaded PDFs so repeated uploads reuse the existing indexed document immediately.
- **Document Management**: List, inspect, and cleanly delete documents (removing metadata, ChromaDB vectors, and stored PDF files).
- **Interactive Frontend**: Clean Streamlit chat interface communicating with FastAPI exclusively over HTTP.

---

## Technology Stack

| Layer               | Technology                                                                                         |
| ------------------- | -------------------------------------------------------------------------------------------------- |
| Backend API         | Python 3.12, FastAPI, Uvicorn, Pydantic, Pydantic Settings, Python-dotenv                          |
| Document Processing | PyMuPDF (`pymupdf`), LangChain Text Splitters (`RecursiveCharacterTextSplitter`), `tiktoken` |
| Embeddings          | FastEmbed (`BAAI/bge-small-en-v1.5`)                                                             |
| Vector Database     | ChromaDB (`PersistentClient`, cosine similarity)                                                 |
| LLM                 | Local Ollama (`qwen2.5-coder:7b` via `httpx` streaming)                                            |
| Frontend            | Streamlit, Requests                                                                                |
| Testing             | Pytest, HTTPX (`TestClient`)                                                                     |

---

## Architecture & RAG Workflow

### System Architecture

```text
Streamlit UI (http://localhost:8501)
        │  HTTP / JSON / multipart-form-data
        ▼
FastAPI Backend (http://127.0.0.1:8000)
  ├── /api/upload     ──▶ Validators ──▶ PyMuPDF ──▶ TextSplitter ──▶ FastEmbed ──▶ ChromaDB + Metadata JSON
  ├── /api/chat       ──▶ RetrievalService (FastEmbed + ChromaDB filtered by document_id) ──▶ Local Ollama LLM
  ├── /api/chat/stream──▶ Real-time NDJSON token stream + deduplicated page citations
  └── /api/documents  ──▶ DocumentRegistry + ChromaDB + Upload Directory Cleanup
```

### RAG Question-Answering Pipeline

1. **Question Input**: User submits `document_id` and `question` to `POST /api/chat`.
2. **Query Embedding**: FastEmbed converts the question into a 384-D query vector (`query_embed`).
3. **Scoped Vector Search**: ChromaDB searches top-`k` (`TOP_K=4`) cosine-similarity matches filtered strictly with `where={"document_id": document_id}`.
4. **Relevance Validation**: Matches below `RELEVANCE_THRESHOLD` (`0.55`) are discarded. If none pass, the pipeline returns `"The requested information was not found in the uploaded document."` (`status: "not_found"`) without calling the local LLM.
5. **Context Preparation**: Surviving chunks are labeled with `[Page N]` and enclosed in `<document_context>` delimiters.
6. **Local LLM Streaming**: Ollama generates and streams a concise answer token-by-token at `temperature=0.2` using the strict grounding system prompt.
7. **Deduplicated Citations**: Page references are deduplicated (keeping the highest relevance score per page) and returned alongside the answer.

---

## Folder Structure

```text
Entoss/
├── app/
│   ├── __init__.py
│   ├── main.py                  # FastAPI app factory, lifespan, CORS, / and /health
│   ├── api/
│   │   ├── __init__.py
│   │   ├── upload.py            # POST /api/upload
│   │   ├── chat.py              # POST /api/chat
│   │   └── documents.py         # GET/DELETE /api/documents
│   ├── core/
│   │   ├── __init__.py
│   │   ├── config.py            # Pydantic Settings configuration
│   │   └── dependencies.py      # ServiceContainer wiring
│   ├── services/
│   │   ├── __init__.py
│   │   ├── pdf_processor.py     # PyMuPDF page-by-page extraction
│   │   ├── text_splitter.py     # Token-aware chunking with page metadata
│   │   ├── embedding_service.py # FastEmbed BAAI/bge-small-en-v1.5 wrapper
│   │   ├── vector_store.py      # ChromaDB PersistentClient + cosine search
│   │   ├── retrieval_service.py # Top-k retrieval + relevance threshold filter
│   │   ├── llm_service.py       # Local Ollama HTTP + streaming integration
│   │   ├── rag_pipeline.py      # Ingestion & QA orchestration
│   │   └── document_registry.py # Persistent JSON document metadata store
│   ├── schemas/
│   │   ├── __init__.py
│   │   └── chat_schema.py       # Pydantic request/response models
│   └── utils/
│       ├── __init__.py
│       └── validators.py        # Safe filenames, MIME/size/PDF signature checks
├── frontend/
│   └── streamlit_app.py         # Streamlit UI communicating via HTTP
├── tests/
│   ├── __init__.py
│   ├── conftest.py              # Fixtures & synthetic PDF builders
│   ├── test_upload.py           # Validation, extraction, chunking, upload, delete tests
│   ├── test_retrieval.py        # Embedding, ChromaDB, isolation, relevance tests
│   └── test_chat.py             # Chat QA, error handling, restart persistence tests
├── data/
│   ├── uploads/                 # Stored PDF files
│   └── chroma_db/               # Persisted ChromaDB vector store
├── .env                         # Local environment variables (git-ignored)
├── .env.example                 # Environment variable template
├── .gitignore
├── requirements.txt
└── README.md
```

---

## Installation (Windows / Python 3.12)

1. **Create and activate a Python 3.12 virtual environment**:

   Using `uv`:

   ```powershell
   uv venv .venv --python 3.12
   .\.venv\Scripts\Activate.ps1
   uv pip install -r requirements.txt
   ```

   Or using standard Python 3.12:

   ```powershell
   py -3.12 -m venv .venv
   .\.venv\Scripts\Activate.ps1
   pip install -r requirements.txt
   ```
2. **Configure environment variables & local Ollama**:

   Ensure Ollama is running locally and has your selected model pulled (e.g. `ollama pull qwen2.5-coder:7b` or `ollama pull llama3.2:3b`).

   Copy `.env.example` to `.env` (if not already present):

   ```powershell
   Copy-Item .env.example .env
   ```

   Edit `.env`:

   ```env
   OLLAMA_BASE_URL=http://127.0.0.1:11434
   OLLAMA_MODEL=qwen2.5-coder:7b
   LLM_TEMPERATURE=0.2
   LLM_TIMEOUT=120.0
   EMBEDDING_MODEL=BAAI/bge-small-en-v1.5
   CHROMA_PATH=data/chroma_db
   UPLOAD_PATH=data/uploads
   CHUNK_SIZE=700
   CHUNK_OVERLAP=100
   TOP_K=4
   RELEVANCE_THRESHOLD=0.55
   MAX_FILE_SIZE_MB=20
   ```

---

## Running the Application

Open two terminals in the project root with the `.venv` activated:

1. **Start the FastAPI backend**:

   ```powershell
   uvicorn app.main:app --reload
   ```

   - API Base URL: `http://127.0.0.1:8000`
   - Swagger UI: `http://127.0.0.1:8000/docs`
2. **Start the Streamlit frontend**:

   ```powershell
   streamlit run frontend/streamlit_app.py
   ```

   - Web UI: `http://localhost:8501`

---

## API Endpoint Documentation

### `GET /`

Returns application name, description, version, and links.

### `GET /health`

Returns service health, configured models, and local Ollama connection/model readiness.

### `POST /api/upload`

Upload a PDF via `multipart/form-data` (`file` field).

**Response (`201 Created`)**:

```json
{
  "document_id": "2c8d1b5a-8a31-48f7-a9c5-1d9a23f0b6d1",
  "filename": "AI_Notes.pdf",
  "total_pages": 25,
  "total_chunks": 65,
  "status": "processed"
}
```

### `POST /api/chat`

Ask a question against a specific uploaded document.

**Request**:

```json
{
  "document_id": "2c8d1b5a-8a31-48f7-a9c5-1d9a23f0b6d1",
  "question": "What is machine learning?"
}
```

**Response (`200 OK` — grounded answer found)**:

```json
{
  "answer": "Machine learning is a subset of artificial intelligence that enables systems to learn patterns from data.",
  "sources": [
    {
      "page_number": 4,
      "relevance_score": 0.8912
    }
  ],
  "status": "success"
}
```

**Response (`200 OK` — no relevant information in document)**:

```json
{
  "answer": "The requested information was not found in the uploaded document.",
  "sources": [],
  "status": "not_found"
}
```

### `POST /api/chat/stream`

Streams NDJSON events (`{"type": "queue", ...}`, `{"type": "token", "content": "..."}`, and `{"type": "done", "status": "success", "sources": [...]}`) for real-time ChatGPT-style typing and FIFO queue updates in the Streamlit UI.

### `GET /api/chat/queue`

Returns live FIFO inference queue metrics (`active`, `pending`, `max_queue_size`, `total_processed`).

### `GET /api/documents`

Returns all uploaded documents and their metadata (`documents` list and `total`).

### `GET /api/documents/{document_id}`

Returns metadata for a single document (`404` if not found).

### `DELETE /api/documents/{document_id}`

Deletes document metadata, all ChromaDB vectors for that `document_id`, and the stored PDF file on disk.

---

## Running Tests

Run the automated Pytest suite (uses mocked Ollama HTTP responses and isolated temporary storage):

```powershell
pytest -v
```

---

## Known Limitations

- **Text-Based PDFs Only**: Scanned or image-only PDFs without an embedded text layer are rejected cleanly because OCR is not included.
- **Single-User Local Demo**: No user authentication or multi-tenant ownership enforcement is implemented; intended for local assessment demonstration.
- **Single-Document Chat Scope**: Each `/api/chat` request targets one selected `document_id` at a time to ensure strict document isolation.
- **First-Run Model Download**: FastEmbed downloads `BAAI/bge-small-en-v1.5` from Hugging Face Hub on first initialization if not already cached locally.

---

## Future Enhancements

- Optional OCR fallback (e.g., Tesseract / RapidOCR) for scanned PDFs.
- Multi-document cross-search mode with per-document citation badges.
- Streaming LLM token responses over NDJSON (`POST /api/chat/stream`).
- User authentication and per-user document ownership isolation.
