"""Tests for PDF validation, extraction, chunking, upload, listing, and deletion."""

import pytest

from app.services.pdf_processor import PDFProcessingError, PDFProcessor
from app.services.text_splitter import TextSplitterService
from tests.conftest import build_blank_pdf_bytes, build_sample_pdf_bytes


SAMPLE_AI_PAGES = [
    (
        "Page 1: Introduction to Artificial Intelligence. "
        "Artificial intelligence is the simulation of human intelligence processes by machines."
    ),
    (
        "Page 2: Machine Learning Fundamentals. "
        "Machine learning is a subset of artificial intelligence that allows systems to learn from data "
        "without being explicitly programmed."
    ),
    (
        "Page 3: Vector Databases. "
        "ChromaDB stores high-dimensional embeddings and enables fast cosine similarity retrieval."
    ),
]


def test_valid_pdf_upload_and_metadata(api_client):
    client, _ = api_client
    pdf_bytes = build_sample_pdf_bytes(SAMPLE_AI_PAGES)

    response = client.post(
        "/api/upload",
        files={"file": ("AI_Notes.pdf", pdf_bytes, "application/pdf")},
    )

    assert response.status_code == 201
    data = response.json()
    assert data["filename"] == "AI_Notes.pdf"
    assert data["total_pages"] == 3
    assert data["total_chunks"] >= 3
    assert data["status"] == "processed"
    assert data["document_id"]

    # Verify document appears in listing and single-document lookup
    list_resp = client.get("/api/documents")
    assert list_resp.status_code == 200
    assert list_resp.json()["total"] == 1

    doc_resp = client.get(f"/api/documents/{data['document_id']}")
    assert doc_resp.status_code == 200
    assert doc_resp.json()["filename"] == "AI_Notes.pdf"


def test_invalid_file_upload_rejected(api_client):
    client, _ = api_client

    # Wrong extension & MIME type
    resp_txt = client.post(
        "/api/upload",
        files={"file": ("notes.txt", b"hello world", "text/plain")},
    )
    assert resp_txt.status_code == 400
    assert "pdf" in resp_txt.json()["detail"].lower()

    # Spoofed .pdf extension with plain text bytes (missing %PDF- signature)
    resp_spoof = client.post(
        "/api/upload",
        files={"file": ("fake.pdf", b"not actually a pdf", "application/pdf")},
    )
    assert resp_spoof.status_code == 400
    assert "signature" in resp_spoof.json()["detail"].lower()


def test_empty_and_oversized_upload_rejected(api_client):
    client, app = api_client

    # 0-byte upload
    resp_empty = client.post(
        "/api/upload",
        files={"file": ("empty.pdf", b"", "application/pdf")},
    )
    assert resp_empty.status_code == 400

    # Exceeds MAX_FILE_SIZE_MB (5 MB in test_settings)
    oversized = b"%PDF-1.4\n" + b"0" * (6 * 1024 * 1024)
    resp_large = client.post(
        "/api/upload",
        files={"file": ("huge.pdf", oversized, "application/pdf")},
    )
    assert resp_large.status_code == 400
    assert "size" in resp_large.json()["detail"].lower()
    # Ensure no files left in upload dir
    assert list(app.state.services.settings.upload_dir.glob("*")) == []


def test_corrupted_pdf_rejected_and_cleaned_up(api_client):
    client, app = api_client
    corrupted_bytes = b"%PDF-1.4\n%%corrupted-binary-stream-no-xref-table\x00\xff\xfe"

    resp = client.post(
        "/api/upload",
        files={"file": ("corrupted.pdf", corrupted_bytes, "application/pdf")},
    )
    assert resp.status_code == 400
    assert "corrupted" in resp.json()["detail"].lower() or "failed" in resp.json()["detail"].lower()
    # Verify temporary upload file was cleaned up
    assert list(app.state.services.settings.upload_dir.glob("*")) == []


def test_blank_scanned_pdf_rejected(api_client):
    client, app = api_client
    blank_pdf = build_blank_pdf_bytes(num_pages=2)

    resp = client.post(
        "/api/upload",
        files={"file": ("scanned.pdf", blank_pdf, "application/pdf")},
    )
    assert resp.status_code == 400
    assert "extractable text" in resp.json()["detail"].lower()
    assert list(app.state.services.settings.upload_dir.glob("*")) == []


def test_pdf_extraction_preserves_page_numbers_and_rejects_encrypted():
    processor = PDFProcessor()

    # Blank middle page should preserve original page numbers 1 and 3
    pdf_bytes = build_sample_pdf_bytes(["First page content", "", "Third page content"])
    result = processor.extract_text(pdf_bytes)
    assert result.total_pages == 3
    assert [p.page_number for p in result.pages] == [1, 3]
    assert "First page" in result.pages[0].text
    assert "Third page" in result.pages[1].text

    # Encrypted PDF must raise PDFProcessingError
    encrypted_bytes = build_sample_pdf_bytes(["Secret page"], encrypt_password="secret123")
    with pytest.raises(PDFProcessingError, match="Encrypted"):
        processor.extract_text(encrypted_bytes)


def test_chunk_generation_preserves_metadata_and_page_isolation():
    processor = PDFProcessor()
    long_page_one = " ".join(
        [f"Sentence {i} discusses neural networks and backpropagation." for i in range(115)]
    )
    pdf_bytes = build_sample_pdf_bytes([long_page_one, "Page two discusses FastAPI routing."])
    extraction = processor.extract_text(pdf_bytes)

    splitter = TextSplitterService(chunk_size=700, chunk_overlap=100)
    chunks = splitter.split_pages(document_id="doc-123", pages=extraction.pages)

    assert len(chunks) >= 3
    assert [c.chunk_index for c in chunks] == list(range(len(chunks)))
    assert all(c.document_id == "doc-123" for c in chunks)

    # Page 1 chunks must stay tagged as page 1; Page 2 chunk must stay tagged as page 2
    page1_chunks = [c for c in chunks if c.page_number == 1]
    page2_chunks = [c for c in chunks if c.page_number == 2]
    assert len(page1_chunks) >= 2
    assert len(page2_chunks) == 1
    assert "FastAPI routing" in page2_chunks[0].text
    assert all("FastAPI routing" not in c.text for c in page1_chunks)


def test_document_deletion_cleans_metadata_vectors_and_file(api_client):
    client, app = api_client
    pdf_bytes = build_sample_pdf_bytes(SAMPLE_AI_PAGES)

    upload_resp = client.post(
        "/api/upload",
        files={"file": ("to_delete.pdf", pdf_bytes, "application/pdf")},
    )
    assert upload_resp.status_code == 201
    doc_id = upload_resp.json()["document_id"]

    services = app.state.services
    assert services.vector_store.count_document_chunks(doc_id) >= 3
    assert len(list(services.settings.upload_dir.glob(f"{doc_id}_*"))) == 1

    del_resp = client.delete(f"/api/documents/{doc_id}")
    assert del_resp.status_code == 200
    assert del_resp.json()["status"] == "deleted"

    # Vectors, file, and metadata must all be removed
    assert services.vector_store.count_document_chunks(doc_id) == 0
    assert len(list(services.settings.upload_dir.glob(f"{doc_id}_*"))) == 0
    assert client.get(f"/api/documents/{doc_id}").status_code == 404
    assert client.delete(f"/api/documents/{doc_id}").status_code == 404


def test_duplicate_pdf_upload_reuses_existing_document(api_client):
    client, app = api_client
    pdf_bytes = build_sample_pdf_bytes(SAMPLE_AI_PAGES)

    first_resp = client.post(
        "/api/upload",
        files={"file": ("AI_Notes.pdf", pdf_bytes, "application/pdf")},
    )
    assert first_resp.status_code == 201
    first_data = first_resp.json()
    assert first_data["status"] == "processed"
    assert first_data["duplicate"] is False

    # Re-upload exact same PDF bytes (even with a different filename)
    dup_resp = client.post(
        "/api/upload",
        files={"file": ("AI_Notes_Copy.pdf", pdf_bytes, "application/pdf")},
    )
    assert dup_resp.status_code == 200
    dup_data = dup_resp.json()
    assert dup_data["document_id"] == first_data["document_id"]
    assert dup_data["status"] == "already_exists"
    assert dup_data["duplicate"] is True

    # Only 1 document in registry and 1 stored PDF on disk
    assert client.get("/api/documents").json()["total"] == 1
    assert len(list(app.state.services.settings.upload_dir.glob("*.pdf"))) == 1

    # Different PDF content with the same filename must still be indexed separately
    updated_bytes = build_sample_pdf_bytes(["Updated PDF content on page one."])
    new_resp = client.post(
        "/api/upload",
        files={"file": ("AI_Notes.pdf", updated_bytes, "application/pdf")},
    )
    assert new_resp.status_code == 201
    new_data = new_resp.json()
    assert new_data["document_id"] != first_data["document_id"]
    assert new_data["duplicate"] is False
    assert client.get("/api/documents").json()["total"] == 2

    # Deleting original allows re-uploading it as a fresh document
    assert client.delete(f"/api/documents/{first_data['document_id']}").status_code == 200
    reupload_resp = client.post(
        "/api/upload",
        files={"file": ("AI_Notes.pdf", pdf_bytes, "application/pdf")},
    )
    assert reupload_resp.status_code == 201
    assert reupload_resp.json()["duplicate"] is False
    assert reupload_resp.json()["document_id"] != first_data["document_id"]

