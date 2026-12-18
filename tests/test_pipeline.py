
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np

from src.ingestion.pipeline import RAGIngestionPipeline


class TestRAGIngestionPipeline(unittest.TestCase):

    def setUp(self):
        self.documents = [
            {
                "text": (
                    "Computer vision enables machines to interpret "
                    "images. " * 30
                ),
                "metadata": {
                    "source": "vision.pdf",
                    "page": 1,
                    "sha256": "abc123",
                },
            }
        ]

    def create_mock_embedder(self, mock_class):
        """Create a mock embedding generator."""

        mock_embedder = MagicMock()
        mock_embedder.embedding_dimension = 384

        def generate_embeddings(texts):
            return np.ones(
                (len(texts), 384),
                dtype=np.float32,
            )

        mock_embedder.generate_embeddings.side_effect = (
            generate_embeddings
        )

        mock_embedder.generate_query_embedding.return_value = (
            np.ones(384, dtype=np.float32)
        )

        mock_class.return_value = mock_embedder

        return mock_embedder

    @patch("src.ingestion.pipeline.ingest_directory")
    @patch("src.ingestion.pipeline.EmbeddingGenerator")
    def test_successful_ingestion(
        self,
        mock_embedder_class,
        mock_ingest,
    ):
        mock_ingest.return_value = {
            "documents": self.documents,
            "total_files": 1,
            "processed_files": 1,
            "duplicate_count": 0,
            "error_count": 0,
            "page_count": 1,
            "duplicates": [],
            "errors": [],
        }

        mock_embedder = self.create_mock_embedder(
            mock_embedder_class
        )

        pipeline = RAGIngestionPipeline(chunk_size=800)

        result = pipeline.ingest("data/documents")

        self.assertGreater(result["chunk_count"], 0)

        self.assertEqual(
            result["embedding_count"],
            result["chunk_count"],
        )

        self.assertEqual(
            result["indexed_count"],
            result["chunk_count"],
        )

        self.assertEqual(
            mock_embedder.generate_embeddings.call_count,
            1,
        )

    @patch("src.ingestion.pipeline.ingest_directory")
    @patch("src.ingestion.pipeline.EmbeddingGenerator")
    def test_empty_directory(
        self,
        mock_embedder_class,
        mock_ingest,
    ):
        mock_ingest.return_value = {
            "documents": [],
            "total_files": 0,
            "processed_files": 0,
            "duplicate_count": 0,
            "error_count": 0,
            "page_count": 0,
            "duplicates": [],
            "errors": [],
        }

        mock_embedder = self.create_mock_embedder(
            mock_embedder_class
        )

        pipeline = RAGIngestionPipeline()

        result = pipeline.ingest("data/documents")

        self.assertEqual(result["chunk_count"], 0)
        self.assertEqual(result["embedding_count"], 0)

        mock_embedder.generate_embeddings.assert_not_called()

    @patch("src.ingestion.pipeline.EmbeddingGenerator")
    def test_search(self, mock_embedder_class):

        self.create_mock_embedder(mock_embedder_class)

        pipeline = RAGIngestionPipeline()

        pipeline.vector_store.add_documents(
            [
                {
                    "text": "Computer vision research",
                    "metadata": {"source": "vision.pdf"},
                }
            ],
            np.ones((1, 384), dtype=np.float32),
        )

        results = pipeline.search(
            "What is computer vision?",
            top_k=1,
        )

        self.assertEqual(len(results), 1)

        self.assertEqual(
            results[0]["text"],
            "Computer vision research",
        )

    @patch("src.ingestion.pipeline.EmbeddingGenerator")
    def test_save_vector_database(self, mock_embedder_class):

        self.create_mock_embedder(mock_embedder_class)

        pipeline = RAGIngestionPipeline()

        pipeline.vector_store.add_documents(
            [
                {
                    "text": "Test document",
                    "metadata": {"source": "test.pdf"},
                }
            ],
            np.ones((1, 384), dtype=np.float32),
        )

        with tempfile.TemporaryDirectory() as temp_dir:

            pipeline.save(temp_dir)

            self.assertTrue(
                (Path(temp_dir) / "faiss.index").exists()
            )

            self.assertTrue(
                (Path(temp_dir) / "documents.npy").exists()
            )


if __name__ == "__main__":
    unittest.main()
