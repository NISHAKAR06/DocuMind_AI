"""Input, filename, and PDF file validation helpers."""

import re
from pathlib import Path
from typing import Optional


ALLOWED_EXTENSIONS = {".pdf"}
ALLOWED_CONTENT_TYPES = {
    "application/pdf",
    "application/x-pdf",
    "application/octet-stream",
}
PDF_MAGIC_BYTES = b"%PDF-"


class ValidationError(ValueError):
    """Raised when user input or uploaded file fails validation."""


def sanitize_filename(filename: Optional[str]) -> str:
    """Sanitize an uploaded filename to prevent path traversal and unsafe characters."""
    if not filename:
        return "document.pdf"

    # Extract only the base name to strip any directory traversal components
    base_name = Path(filename.replace("\\", "/")).name.strip()
    if not base_name:
        return "document.pdf"

    stem = Path(base_name).stem
    suffix = Path(base_name).suffix.lower() or ".pdf"

    # Replace unsafe characters with underscores
    safe_stem = re.sub(r"[^A-Za-z0-9._-]+", "_", stem).strip("._-")
    if not safe_stem:
        safe_stem = "document"

    safe_stem = safe_stem[:120]
    return f"{safe_stem}{suffix}"


def validate_pdf_upload(
    filename: Optional[str],
    content_type: Optional[str],
    content: bytes,
    max_file_size_bytes: int,
) -> str:
    """Validate uploaded file extension, MIME type, size, and PDF magic bytes.

    Returns the sanitized filename if all checks pass.
    Raises ValidationError with a descriptive message on failure.
    """
    if not filename or not filename.strip():
        raise ValidationError("Filename is missing.")

    safe_name = sanitize_filename(filename)
    extension = Path(safe_name).suffix.lower()
    if extension not in ALLOWED_EXTENSIONS:
        raise ValidationError(
            f"Unsupported file extension '{extension or 'none'}'. Only PDF (.pdf) files are allowed."
        )

    if content_type:
        normalized_mime = content_type.split(";")[0].strip().lower()
        if normalized_mime and normalized_mime not in ALLOWED_CONTENT_TYPES:
            raise ValidationError(
                f"Unsupported content type '{normalized_mime}'. Expected 'application/pdf'."
            )

    if not content:
        raise ValidationError("Uploaded file is empty (0 bytes).")

    if len(content) > max_file_size_bytes:
        max_mb = max_file_size_bytes / (1024 * 1024)
        raise ValidationError(
            f"File exceeds maximum allowed size of {max_mb:.0f} MB."
        )

    if PDF_MAGIC_BYTES not in content[:1024]:
        raise ValidationError(
            "Invalid PDF file content: missing PDF file signature (%PDF-)."
        )

    return safe_name


def validate_non_empty_text(text: Optional[str], field_name: str = "input") -> str:
    """Validate that a text input is non-null and non-empty after stripping."""
    if text is None or not isinstance(text, str):
        raise ValidationError(f"{field_name} must be a non-empty string.")
    cleaned = text.strip()
    if not cleaned:
        raise ValidationError(f"{field_name} cannot be empty or whitespace only.")
    return cleaned

