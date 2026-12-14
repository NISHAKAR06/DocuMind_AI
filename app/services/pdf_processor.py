"""PDF text extraction service using PyMuPDF (fitz)."""

from dataclasses import dataclass
from pathlib import Path
from typing import Union
import pymupdf


class PDFProcessingError(Exception):
    """Raised when a PDF cannot be opened, decrypted, or has no extractable text."""


@dataclass(frozen=True)
class PageContent:
    """Extracted text content for a single PDF page (1-indexed)."""

    page_number: int
    text: str


@dataclass(frozen=True)
class PDFExtractionResult:
    """Result of extracting text page by page from a PDF document."""

    total_pages: int
    pages: list[PageContent]


class PDFProcessor:
    """Validates and extracts page-level text from PDF files using PyMuPDF."""

    def extract_text(self, source: Union[str, Path, bytes]) -> PDFExtractionResult:
        """Extract text page by page from a PDF file path or raw bytes.

        Preserves original 1-based page numbers and rejects empty, encrypted,
        corrupted, or scanned image-only PDFs with clear error messages.
        """
        doc = None
        try:
            if isinstance(source, (str, Path)):
                path = Path(source)
                if not path.exists() or not path.is_file():
                    raise PDFProcessingError("PDF file does not exist on disk.")
                raw_bytes = path.read_bytes()
                if not raw_bytes:
                    raise PDFProcessingError("PDF file is empty (0 bytes).")
                # Open from memory buffer to avoid OS file locks on Windows during cleanup
                doc = pymupdf.open(stream=raw_bytes, filetype="pdf")
            elif isinstance(source, bytes):
                if not source:
                    raise PDFProcessingError("PDF content is empty (0 bytes).")
                doc = pymupdf.open(stream=source, filetype="pdf")
            else:
                raise PDFProcessingError("Unsupported PDF source type.")

            if doc.needs_pass or doc.is_encrypted:
                raise PDFProcessingError(
                    "Encrypted or password-protected PDFs are not supported. Please upload an unlocked PDF."
                )

            total_pages = len(doc)
            if total_pages == 0:
                raise PDFProcessingError("The uploaded PDF contains zero pages.")

            pages: list[PageContent] = []
            for page_idx in range(total_pages):
                page = doc.load_page(page_idx)
                raw_text = page.get_text("text") or ""
                cleaned_text = raw_text.strip()
                if cleaned_text:
                    pages.append(PageContent(page_number=page_idx + 1, text=cleaned_text))

            if not pages:
                raise PDFProcessingError(
                    "No extractable text was found in the PDF. "
                    "It appears to be a scanned or image-only document."
                )

            return PDFExtractionResult(total_pages=total_pages, pages=pages)

        except PDFProcessingError:
            raise
        except (pymupdf.FileDataError, RuntimeError, ValueError) as exc:
            raise PDFProcessingError(
                f"Corrupted or unreadable PDF file: {exc}"
            ) from exc
        except Exception as exc:
            raise PDFProcessingError(
                f"Failed to process PDF file: {exc}"
            ) from exc
        finally:
            if doc is not None:
                doc.close()

