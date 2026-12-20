
import hashlib
from pathlib import Path
from typing import Any

from src.ingestion.pdf_loader import (
    extract_pdf,
    PDFIngestionError,
)


def calculate_file_hash(file_path: str | Path) -> str:
    """Calculate SHA-256 hash of a file."""

    path = Path(file_path)
    sha256 = hashlib.sha256()

    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            sha256.update(chunk)

    return sha256.hexdigest()


def ingest_directory(directory: str | Path) -> dict[str, Any]:
    """
    Ingest all PDFs from a directory.

    Features:
    - Batch PDF processing
    - SHA-256 duplicate detection
    - Source metadata preservation
    - Individual file error reporting
    """

    folder = Path(directory)

    if not folder.exists():
        raise FileNotFoundError(
            f"Directory not found: {folder}"
        )

    if not folder.is_dir():
        raise NotADirectoryError(
            f"Not a directory: {folder}"
        )

    documents = []
    duplicates = []
    errors = []

    seen_hashes = {}

    pdf_files = sorted(
        folder.glob("*.pdf"),
        key=lambda path: path.name.lower()
    )

    for pdf_path in pdf_files:

        try:
            file_hash = calculate_file_hash(pdf_path)

            if file_hash in seen_hashes:
                duplicates.append({
                    "source": pdf_path.name,
                    "duplicate_of": seen_hashes[file_hash],
                    "sha256": file_hash,
                })
                continue

            pages = extract_pdf(pdf_path)

            for page in pages:
                page["metadata"]["sha256"] = file_hash

            documents.extend(pages)
            seen_hashes[file_hash] = pdf_path.name

        except (PDFIngestionError, OSError) as exc:
            errors.append({
                "source": pdf_path.name,
                "error": str(exc),
            })

    return {
        "documents": documents,
        "duplicates": duplicates,
        "errors": errors,
        "total_files": len(pdf_files),
        "processed_files": len(seen_hashes),
        "duplicate_count": len(duplicates),
        "error_count": len(errors),
        "page_count": len(documents),
    }
