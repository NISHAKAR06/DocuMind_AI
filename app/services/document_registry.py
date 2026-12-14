"""Thread-safe persistent JSON registry for uploaded document metadata."""

import hashlib
import json
import threading
from pathlib import Path
from typing import Optional

from app.schemas.chat_schema import DocumentMetadata


def compute_sha256(content: bytes) -> str:
    """Compute hex SHA-256 digest for file deduplication."""
    return hashlib.sha256(content).hexdigest()


class DocumentRegistry:
    """Manages persistent storage of document metadata on disk."""

    def __init__(self, metadata_file: Path) -> None:
        self._metadata_file = Path(metadata_file)
        self._lock = threading.Lock()
        self._metadata_file.parent.mkdir(parents=True, exist_ok=True)
        if not self._metadata_file.exists():
            self._write_all({})

    def _read_all(self) -> dict[str, dict]:
        if not self._metadata_file.exists():
            return {}
        raw = self._metadata_file.read_text(encoding="utf-8").strip()
        if not raw:
            return {}
        data = json.loads(raw)
        if not isinstance(data, dict):
            return {}
        return data

    def _write_all(self, data: dict[str, dict]) -> None:
        tmp_path = self._metadata_file.with_suffix(".tmp")
        tmp_path.write_text(json.dumps(data, indent=2), encoding="utf-8")
        tmp_path.replace(self._metadata_file)

    def register(self, metadata: DocumentMetadata) -> DocumentMetadata:
        """Save or update a document metadata record."""
        with self._lock:
            records = self._read_all()
            records[metadata.document_id] = metadata.model_dump()
            self._write_all(records)
        return metadata

    def get(self, document_id: str) -> Optional[DocumentMetadata]:
        """Retrieve metadata for a single document ID, or None if not found."""
        with self._lock:
            records = self._read_all()
            item = records.get(document_id)
            return DocumentMetadata(**item) if item else None

    def find_by_hash(
        self,
        file_hash: str,
        upload_dir: Optional[Path] = None,
    ) -> Optional[DocumentMetadata]:
        """Find an existing document matching file_hash, backfilling legacy records if needed."""
        if not file_hash:
            return None

        with self._lock:
            records = self._read_all()
            updated = False
            matched: Optional[DocumentMetadata] = None

            for doc_id, item in records.items():
                existing_hash = item.get("file_hash") or ""
                if not existing_hash and upload_dir is not None:
                    stored_name = item.get("stored_filename")
                    if stored_name:
                        candidate_path = Path(upload_dir) / stored_name
                        if candidate_path.is_file():
                            existing_hash = compute_sha256(candidate_path.read_bytes())
                            item["file_hash"] = existing_hash
                            records[doc_id] = item
                            updated = True

                if existing_hash == file_hash:
                    matched = DocumentMetadata(**item)
                    break

            if updated:
                self._write_all(records)

            return matched

    def list_all(self) -> list[DocumentMetadata]:
        """Return all registered documents sorted newest-first."""
        with self._lock:
            records = self._read_all()
            items = [DocumentMetadata(**v) for v in records.values()]
        items.sort(key=lambda doc: doc.uploaded_at, reverse=True)
        return items

    def delete(self, document_id: str) -> Optional[DocumentMetadata]:
        """Remove a document record and return the deleted metadata if present."""
        with self._lock:
            records = self._read_all()
            removed = records.pop(document_id, None)
            if removed is not None:
                self._write_all(records)
                return DocumentMetadata(**removed)
            return None
