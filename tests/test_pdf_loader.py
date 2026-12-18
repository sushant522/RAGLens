
import tempfile
import unittest
from pathlib import Path

import pymupdf

from src.ingestion.pdf_loader import (
    extract_pdf,
    PDFIngestionError
)


class TestPDFIngestion(unittest.TestCase):

    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.pdf_path = Path(self.temp_dir.name) / "sample.pdf"

    def tearDown(self):
        self.temp_dir.cleanup()

    def create_pdf(self, pages):
        """Create a temporary PDF with the given page contents."""

        with pymupdf.open() as document:
            for text in pages:
                page = document.new_page()
                page.insert_text((72, 72), text)

            document.save(self.pdf_path)

    def test_extract_text_from_pdf(self):
        self.create_pdf([
            "RAGLens document ingestion test",
            "Second page content"
        ])

        result = extract_pdf(self.pdf_path)

        self.assertEqual(len(result), 2)
        self.assertEqual(
            result[0]["text"],
            "RAGLens document ingestion test"
        )
        self.assertEqual(
            result[1]["text"],
            "Second page content"
        )

    def test_page_metadata_is_preserved(self):
        self.create_pdf([
            "First page",
            "Second page"
        ])

        result = extract_pdf(self.pdf_path)

        self.assertEqual(result[0]["metadata"]["page"], 1)
        self.assertEqual(result[1]["metadata"]["page"], 2)

        self.assertEqual(
            result[0]["metadata"]["source"],
            "sample.pdf"
        )

        self.assertEqual(
            result[0]["metadata"]["total_pages"],
            2
        )

    def test_missing_pdf(self):
        missing = Path(self.temp_dir.name) / "missing.pdf"

        with self.assertRaises(FileNotFoundError):
            extract_pdf(missing)

    def test_invalid_extension(self):
        invalid = Path(self.temp_dir.name) / "sample.txt"
        invalid.write_text("This is not a PDF", encoding="utf-8")

        with self.assertRaises(PDFIngestionError):
            extract_pdf(invalid)

    def test_corrupted_pdf(self):
        self.pdf_path.write_bytes(b"Invalid PDF content")

        with self.assertRaises(PDFIngestionError):
            extract_pdf(self.pdf_path)

    def test_empty_pdf(self):
        # Create a valid PDF containing one blank page.
        with pymupdf.open() as document:
            document.new_page()
            document.save(self.pdf_path)

        # The loader should reject PDFs without extractable text.
        with self.assertRaises(PDFIngestionError):
            extract_pdf(self.pdf_path)


if __name__ == "__main__":
    unittest.main()
