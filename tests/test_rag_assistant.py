
import tempfile
import unittest
from unittest.mock import MagicMock

import numpy as np

from src.generation.rag_assistant import RAGAssistant
from src.retrieval.vector_store import VectorStore


class TestRAGAssistant(unittest.TestCase):

    def setUp(self):

        self.vector_store = VectorStore(dimension=3)

        self.vector_store.add_documents(
            [
                {
                    "text": "CNNs are used for image classification.",
                    "metadata": {
                        "source": "vision.pdf",
                        "page": 5,
                        "chunk_id": 1,
                    },
                },
                {
                    "text": "Transformers use attention mechanisms.",
                    "metadata": {
                        "source": "transformers.pdf",
                        "page": 3,
                        "chunk_id": 2,
                    },
                },
            ],
            np.array(
                [
                    [1.0, 0.0, 0.0],
                    [0.0, 1.0, 0.0],
                ],
                dtype=np.float32,
            ),
        )

        self.pipeline = MagicMock()

        # Match the three-dimensional test FAISS index.
        self.pipeline.embedder.embedding_dimension = 3

        self.pipeline.embedder.generate_query_embedding.return_value = (
            np.array([1.0, 0.0, 0.0], dtype=np.float32)
        )

        self.generator = MagicMock()

        self.generator.generate_answer.return_value = {
            "answer": "CNNs are used for image classification [1].",
            "sources": [
                {
                    "citation_id": 1,
                    "source": "vision.pdf",
                    "page": 5,
                    "chunk_id": 1,
                    "score": 1.0,
                    "text": "CNNs are used for image classification.",
                }
            ],
            "abstained": False,
            "model": "test-model",
        }

        self.assistant = RAGAssistant(
            vector_store=self.vector_store,
            embedding_pipeline=self.pipeline,
            answer_generator=self.generator,
            top_k=1,
        )

    def test_successful_question_answering(self):

        result = self.assistant.ask(
            "What are CNNs used for?"
        )

        self.assertIn("CNNs", result["answer"])
        self.assertEqual(len(result["sources"]), 1)
        self.assertFalse(result["abstained"])

    def test_retrieval_is_called(self):

        self.assistant.ask("What are CNNs?")

        self.pipeline.embedder.generate_query_embedding.assert_called_once()

    def test_answer_generator_is_called(self):

        self.assistant.ask("What are CNNs?")

        self.generator.generate_answer.assert_called_once()

    def test_no_relevant_documents(self):

        empty_store = VectorStore(dimension=3)

        assistant = RAGAssistant(
            vector_store=empty_store,
            embedding_pipeline=self.pipeline,
            answer_generator=self.generator,
        )

        result = assistant.ask("What is quantum computing?")

        self.assertTrue(result["abstained"])
        self.assertEqual(result["sources"], [])

        self.generator.generate_answer.assert_not_called()

    def test_empty_question(self):

        with self.assertRaises(ValueError):
            self.assistant.ask("   ")

    def test_invalid_top_k(self):

        with self.assertRaises(ValueError):
            RAGAssistant(
                vector_store=self.vector_store,
                embedding_pipeline=self.pipeline,
                answer_generator=self.generator,
                top_k=0,
            )

    def test_retrieved_documents_are_returned(self):

        result = self.assistant.ask("What are CNNs?")

        self.assertEqual(
            len(result["retrieved_documents"]),
            1,
        )

        self.assertEqual(
            result["retrieved_documents"][0]["metadata"]["source"],
            "vision.pdf",
        )

    def test_saved_index_loading(self):

        with tempfile.TemporaryDirectory() as temp_dir:

            self.vector_store.save(temp_dir)

            assistant = RAGAssistant.from_saved_index(
                directory=temp_dir,
                embedding_pipeline=self.pipeline,
                answer_generator=self.generator,
                top_k=1,
            )

            result = assistant.ask("What are CNNs?")

            self.assertIn("CNNs", result["answer"])
            self.assertEqual(
                assistant.vector_store.total_documents,
                2,
            )


if __name__ == "__main__":
    unittest.main()
