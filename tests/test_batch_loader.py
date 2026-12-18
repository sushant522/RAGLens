
import tempfile
import unittest
from pathlib import Path

import pymupdf

from src.ingestion.batch_loader import (
    calculate_file_hash,
    ingest_directory,
)


class TestBatchPDFIngestion(unittest.TestCase):

    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.folder = Path(self.temp_dir.name)

    def tearDown(self):
        self.temp_dir.cleanup()

    def create_pdf(self, filename, text):
        """Create a PDF containing the given text."""

        pdf_path = self.folder / filename

        with pymupdf.open() as document:
            page = document.new_page()
            page.insert_text((72, 72), text)
            document.save(pdf_path)

        return pdf_path

    def test_file_hash_is_consistent(self):
        pdf_path = self.create_pdf(
            "sample.pdf",
            "RAGLens hash test"
        )

        first_hash = calculate_file_hash(pdf_path)
        second_hash = calculate_file_hash(pdf_path)

        self.assertEqual(first_hash, second_hash)
        self.assertEqual(len(first_hash), 64)

    def test_batch_ingestion(self):
        self.create_pdf("first.pdf", "First document")
        self.create_pdf("second.pdf", "Second document")

        result = ingest_directory(self.folder)

        self.assertEqual(result["total_files"], 2)
        self.assertEqual(result["processed_files"], 2)
        self.assertEqual(result["page_count"], 2)
        self.assertEqual(result["error_count"], 0)

    def test_duplicate_pdf_detection(self):
        original = self.create_pdf(
            "first.pdf",
            "Duplicate document content"
        )

        duplicate = self.folder / "second.pdf"
        duplicate.write_bytes(original.read_bytes())

        result = ingest_directory(self.folder)

        self.assertEqual(result["total_files"], 2)
        self.assertEqual(result["processed_files"], 1)
        self.assertEqual(result["duplicate_count"], 1)
        self.assertEqual(result["page_count"], 1)

        self.assertEqual(
            result["duplicates"][0]["duplicate_of"],
            "first.pdf"
        )

    def test_corrupted_pdf_is_reported(self):
        self.create_pdf("valid.pdf", "Valid document")

        corrupted = self.folder / "broken.pdf"
        corrupted.write_bytes(b"Not a valid PDF")

        result = ingest_directory(self.folder)

        self.assertEqual(result["error_count"], 1)
        self.assertEqual(result["processed_files"], 1)

        self.assertEqual(
            result["errors"][0]["source"],
            "broken.pdf"
        )

    def test_empty_directory(self):
        result = ingest_directory(self.folder)

        self.assertEqual(result["total_files"], 0)
        self.assertEqual(result["page_count"], 0)
        self.assertEqual(result["error_count"], 0)

    def test_missing_directory(self):
        missing = self.folder / "missing"

        with self.assertRaises(FileNotFoundError):
            ingest_directory(missing)


if __name__ == "__main__":
    unittest.main()
