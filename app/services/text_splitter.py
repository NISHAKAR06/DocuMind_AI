"""Token-aware text chunking service preserving page metadata."""

from dataclasses import dataclass
from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.services.pdf_processor import PageContent


@dataclass(frozen=True)
class DocumentChunk:
    """A text chunk paired with document, page, and sequence metadata."""

    document_id: str
    page_number: int
    chunk_index: int
    text: str

    def to_metadata(self) -> dict[str, str | int]:
        """Return metadata dictionary compatible with ChromaDB."""
        return {
            "document_id": self.document_id,
            "page_number": self.page_number,
            "chunk_index": self.chunk_index,
        }


class TextSplitterService:
    """Splits extracted PDF pages into overlapping chunks without mixing pages."""

    def __init__(self, chunk_size: int = 700, chunk_overlap: int = 100) -> None:
        if chunk_size <= 0:
            raise ValueError("chunk_size must be greater than 0.")
        if chunk_overlap < 0 or chunk_overlap >= chunk_size:
            raise ValueError("chunk_overlap must be >= 0 and less than chunk_size.")

        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

        # Use token-aware RecursiveCharacterTextSplitter via tiktoken when available.
        try:
            self._splitter = RecursiveCharacterTextSplitter.from_tiktoken_encoder(
                encoding_name="cl100k_base",
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap,
                separators=["\n\n", "\n", ". ", " ", ""],
            )
        except Exception:
            # Fallback to character-based approximation (~4 chars/token) if tiktoken cache fails
            self._splitter = RecursiveCharacterTextSplitter(
                chunk_size=chunk_size * 4,
                chunk_overlap=chunk_overlap * 4,
                separators=["\n\n", "\n", ". ", " ", ""],
            )

    def split_pages(
        self,
        document_id: str,
        pages: list[PageContent],
    ) -> list[DocumentChunk]:
        """Split each page independently into chunks while preserving page_number."""
        if not document_id or not document_id.strip():
            raise ValueError("document_id must be a non-empty string.")
        if not pages:
            return []

        chunks: list[DocumentChunk] = []
        chunk_index = 0

        for page in pages:
            page_text = page.text.strip()
            if not page_text:
                continue

            split_texts = self._splitter.split_text(page_text)
            for fragment in split_texts:
                cleaned = fragment.strip()
                if not cleaned:
                    continue
                chunks.append(
                    DocumentChunk(
                        document_id=document_id,
                        page_number=page.page_number,
                        chunk_index=chunk_index,
                        text=cleaned,
                    )
                )
                chunk_index += 1

        return chunks

