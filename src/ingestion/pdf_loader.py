
from pathlib import Path
from typing import Any

import pymupdf


class PDFIngestionError(Exception):
    """Raised when a PDF cannot be processed."""


def extract_pdf(pdf_path: str | Path) -> list[dict[str, Any]]:
    """
    Extract text from a PDF page by page.

    Preserves document name, file path and page number.
    """

    path = Path(pdf_path)

    if not path.exists():
        raise FileNotFoundError(f"PDF not found: {path}")

    if not path.is_file():
        raise PDFIngestionError(f"Not a file: {path}")

    if path.suffix.lower() != ".pdf":
        raise PDFIngestionError("Only PDF files are supported.")

    try:
        extracted_pages = []

        with pymupdf.open(path) as document:

            if document.is_encrypted:
                raise PDFIngestionError(
                    f"Encrypted PDF: {path.name}"
                )

            if document.page_count == 0:
                raise PDFIngestionError(
                    f"PDF has no pages: {path.name}"
                )

            total_pages = document.page_count

            for page_number, page in enumerate(document, start=1):

                text = page.get_text("text").strip()

                if not text:
                    continue

                extracted_pages.append({
                    "text": text,
                    "metadata": {
                        "source": path.name,
                        "source_path": str(path.resolve()),
                        "page": page_number,
                        "total_pages": total_pages
                    }
                })

        if not extracted_pages:
            raise PDFIngestionError(
                f"No extractable text in: {path.name}"
            )

        return extracted_pages

    except PDFIngestionError:
        raise

    except Exception as exc:
        raise PDFIngestionError(
            f"Failed to process {path.name}: {exc}"
        ) from exc
