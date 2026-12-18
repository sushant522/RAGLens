
import tempfile
import unittest
from pathlib import Path

import numpy as np

from src.retrieval.vector_store import VectorStore


class TestVectorStore(unittest.TestCase):

    def setUp(self):
        self.store = VectorStore(dimension=3)

        self.documents = [
            {
                "text": "Computer vision detects objects.",
                "metadata": {"source": "vision.pdf", "page": 1},
            },
            {
                "text": "Machine learning trains models.",
                "metadata": {"source": "ml.pdf", "page": 2},
            },
            {
                "text": "Deep learning uses neural networks.",
                "metadata": {"source": "dl.pdf", "page": 3},
            },
        ]

        self.embeddings = np.array(
            [
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float32,
        )

    def test_add_documents(self):
        self.store.add_documents(
            self.documents,
            self.embeddings,
        )

        self.assertEqual(self.store.total_documents, 3)

    def test_search_returns_most_similar_document(self):
        self.store.add_documents(
            self.documents,
            self.embeddings,
        )

        results = self.store.search(
            np.array([1.0, 0.0, 0.0], dtype=np.float32),
            top_k=1,
        )

        self.assertEqual(len(results), 1)

        self.assertEqual(
            results[0]["text"],
            "Computer vision detects objects.",
        )

    def test_search_preserves_metadata(self):
        self.store.add_documents(
            self.documents,
            self.embeddings,
        )

        results = self.store.search(
            np.array([1.0, 0.0, 0.0], dtype=np.float32),
        )

        self.assertEqual(
            results[0]["metadata"]["source"],
            "vision.pdf",
        )

    def test_search_respects_top_k(self):
        self.store.add_documents(
            self.documents,
            self.embeddings,
        )

        results = self.store.search(
            np.array([1.0, 0.0, 0.0], dtype=np.float32),
            top_k=2,
        )

        self.assertEqual(len(results), 2)

    def test_empty_store(self):
        results = self.store.search(
            np.array([1.0, 0.0, 0.0], dtype=np.float32)
        )

        self.assertEqual(results, [])

    def test_invalid_dimension(self):
        with self.assertRaises(ValueError):
            VectorStore(dimension=0)

    def test_mismatched_document_count(self):
        with self.assertRaises(ValueError):
            self.store.add_documents(
                self.documents,
                self.embeddings[:2],
            )

    def test_invalid_embedding_dimension(self):
        with self.assertRaises(ValueError):
            self.store.add_documents(
                self.documents,
                np.ones((3, 4), dtype=np.float32),
            )

    def test_invalid_top_k(self):
        with self.assertRaises(ValueError):
            self.store.search(
                np.array([1.0, 0.0, 0.0]),
                top_k=0,
            )

    def test_invalid_query_dimension(self):
        with self.assertRaises(ValueError):
            self.store.search(
                np.array([1.0, 0.0]),
            )

    def test_non_finite_embeddings(self):
        invalid_embeddings = self.embeddings.copy()
        invalid_embeddings[0, 0] = np.nan

        with self.assertRaises(ValueError):
            self.store.add_documents(
                self.documents,
                invalid_embeddings,
            )

    def test_hybrid_search_uses_keyword_evidence(self):
        documents = [
            {"text": "Solar programme generated 360 megawatt-hours during the first year.", "metadata": {"source": "solar.pdf", "page": 1}},
            {"text": "A local maintenance contractor performs a visual inspection every six months.", "metadata": {"source": "solar.pdf", "page": 2}},
            {"text": "The project team checks inverter status remotely each week.", "metadata": {"source": "solar.pdf", "page": 2}},
        ]
        embeddings = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.9, 0.1, 0.0]], dtype=np.float32)
        self.store = VectorStore(dimension=3)
        self.store.add_documents(documents, embeddings)
        results = self.store.hybrid_search(
            "How often does the contractor perform a visual inspection?",
            np.array([1.0, 0.0, 0.0], dtype=np.float32),
            top_k=1,
        )
        self.assertEqual(results[0]["metadata"]["page"], 2)
        self.assertEqual(results[0]["metadata"]["source"], "solar.pdf")
        self.assertEqual(results[0]["retrieval_method"], "hybrid_rrf")

    def test_hybrid_search_rejects_invalid_query(self):
        with self.assertRaises(ValueError):
            self.store.hybrid_search("   ", np.array([1.0, 0.0, 0.0]), top_k=1)

    def test_save_and_load(self):
        self.store.add_documents(
            self.documents,
            self.embeddings,
        )

        with tempfile.TemporaryDirectory() as temp_dir:

            self.store.save(temp_dir)

            loaded_store = VectorStore.load(
                temp_dir,
                dimension=3,
            )

            self.assertEqual(
                loaded_store.total_documents,
                3,
            )

            results = loaded_store.search(
                np.array([1.0, 0.0, 0.0]),
                top_k=1,
            )

            self.assertEqual(
                results[0]["text"],
                "Computer vision detects objects.",
            )

    def test_load_missing_index(self):
        with tempfile.TemporaryDirectory() as temp_dir:

            with self.assertRaises(FileNotFoundError):
                VectorStore.load(temp_dir, dimension=3)


if __name__ == "__main__":
    unittest.main()
