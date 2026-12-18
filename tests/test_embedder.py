
import unittest
from unittest.mock import MagicMock, patch

import numpy as np

from src.embeddings.embedder import EmbeddingGenerator


class TestEmbeddingGenerator(unittest.TestCase):

    def setUp(self):
        self.generator = EmbeddingGenerator()

    @patch("src.embeddings.embedder.SentenceTransformer")
    def test_embedding_generation(self, mock_model_class):
        mock_model = MagicMock()

        mock_model.encode.return_value = np.ones(
            (2, 384),
            dtype=np.float32,
        )

        mock_model_class.return_value = mock_model

        generator = EmbeddingGenerator()

        result = generator.generate_embeddings([
            "Computer vision research",
            "Machine learning applications",
        ])

        self.assertEqual(result.shape, (2, 384))
        self.assertEqual(result.dtype, np.float32)

    @patch("src.embeddings.embedder.SentenceTransformer")
    def test_embeddings_are_normalized(self, mock_model_class):
        mock_model = MagicMock()

        vectors = np.ones((2, 384), dtype=np.float32)
        vectors = vectors / np.linalg.norm(
            vectors,
            axis=1,
            keepdims=True,
        )

        mock_model.encode.return_value = vectors
        mock_model_class.return_value = mock_model

        generator = EmbeddingGenerator()

        result = generator.generate_embeddings([
            "First document",
            "Second document",
        ])

        norms = np.linalg.norm(result, axis=1)

        np.testing.assert_allclose(
            norms,
            [1.0, 1.0],
            rtol=1e-5,
            atol=1e-6,
        )

    def test_empty_input(self):
        result = self.generator.generate_embeddings([])

        self.assertEqual(result.shape, (0, 384))

    def test_empty_text_is_rejected(self):
        with self.assertRaises(ValueError):
            self.generator.generate_embeddings([""])

    def test_non_string_input_is_rejected(self):
        with self.assertRaises(TypeError):
            self.generator.generate_embeddings([123])

    def test_invalid_batch_size(self):
        with self.assertRaises(ValueError):
            EmbeddingGenerator(batch_size=0)

    @patch("src.embeddings.embedder.SentenceTransformer")
    def test_query_embedding(self, mock_model_class):
        mock_model = MagicMock()

        mock_model.encode.return_value = np.ones(
            (1, 384),
            dtype=np.float32,
        )

        mock_model_class.return_value = mock_model

        generator = EmbeddingGenerator()

        result = generator.generate_query_embedding(
            "What is computer vision?"
        )

        self.assertEqual(result.shape, (384,))

    def test_invalid_query(self):
        with self.assertRaises(ValueError):
            self.generator.generate_query_embedding("   ")


if __name__ == "__main__":
    unittest.main()
