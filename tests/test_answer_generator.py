
import os
import unittest
from unittest.mock import MagicMock, patch

from src.generation.answer_generator import AnswerGenerator


class TestAnswerGenerator(unittest.TestCase):

    def setUp(self):
        self.client = MagicMock()

        self.generator = AnswerGenerator(
            model_name="test-model",
            api_key="test-api-key",
            client=self.client,
        )

        self.documents = [
            {
                "text": "Machine learning is a subset of artificial intelligence.",
                "metadata": {
                    "source": "ml_notes.pdf",
                    "page": 2,
                    "chunk_id": "chunk_1",
                },
                "score": 0.92,
            }
        ]

    def test_successful_answer_generation(self):
        self.client.models.generate_content.return_value.text = (
            "Machine learning is a subset of AI [1]."
        )

        result = self.generator.generate_answer(
            "What is machine learning?",
            self.documents,
        )

        self.assertIn("Machine learning", result["answer"])
        self.assertEqual(len(result["sources"]), 1)
        self.assertFalse(result["abstained"])
        self.assertEqual(result["model"], "test-model")
        self.client.models.generate_content.assert_called_once()

    def test_empty_retrieved_documents(self):
        result = self.generator.generate_answer(
            "What is machine learning?",
            [],
        )

        self.assertTrue(result["abstained"])
        self.assertEqual(result["sources"], [])
        self.client.models.generate_content.assert_not_called()

    def test_blank_documents_are_ignored(self):
        documents = [
            {"text": "   ", "metadata": {}},
            self.documents[0],
        ]

        self.client.models.generate_content.return_value.text = "Answer [1]."

        result = self.generator.generate_answer(
            "What is machine learning?",
            documents,
        )

        self.assertEqual(len(result["sources"]), 1)
        self.assertEqual(result["sources"][0]["source"], "ml_notes.pdf")

    def test_empty_question_is_rejected(self):
        with self.assertRaises(ValueError):
            self.generator.generate_answer("", self.documents)

        with self.assertRaises(ValueError):
            self.generator.generate_answer("   ", self.documents)

    def test_invalid_documents_type(self):
        with self.assertRaises(TypeError):
            self.generator.generate_answer("Question?", "not a list")

        with self.assertRaises(TypeError):
            self.generator.generate_answer(
                "Question?",
                [{"text": 123, "metadata": {}}],
            )

    def test_invalid_document_metadata_type(self):
        with self.assertRaises(TypeError):
            self.generator.generate_answer(
                "Question?",
                [{"text": "Some text", "metadata": "invalid"}],
            )

    def test_invalid_max_tokens(self):
        with self.assertRaises(ValueError):
            AnswerGenerator(
                model_name="test-model",
                api_key="test-key",
                client=self.client,
                max_output_tokens=0,
            )

    def test_missing_token_configuration(self):
        with patch.dict(os.environ, {}, clear=True):
            with patch("src.generation.answer_generator.load_dotenv"):
                with self.assertRaisesRegex(ValueError, "GEMINI_API_KEY"):
                    AnswerGenerator(
                        model_name="test-model",
                        client=self.client,
                    )

    def test_missing_model_configuration(self):
        generator = AnswerGenerator(
            api_key="test-key",
            client=self.client,
        )

        self.assertEqual(generator.model_name, "gemini-3.8-flash")

    def test_empty_model_response(self):
        self.client.models.generate_content.return_value.text = ""

        with self.assertRaises(RuntimeError):
            self.generator.generate_answer(
                "What is machine learning?",
                self.documents,
            )

    def test_source_metadata_is_preserved(self):
        self.client.models.generate_content.return_value.text = "Answer [1]."

        result = self.generator.generate_answer(
            "What is machine learning?",
            self.documents,
        )

        source = result["sources"][0]

        self.assertEqual(source["citation_id"], "[1]")
        self.assertEqual(source["source"], "ml_notes.pdf")
        self.assertEqual(source["page"], 2)
        self.assertEqual(source["chunk_id"], "chunk_1")
        self.assertEqual(source["score"], 0.92)

    def test_abstention_response_is_detected(self):
        self.client.models.generate_content.return_value.text = (
            "I cannot answer this question from the provided documents."
        )

        result = self.generator.generate_answer(
            "What is quantum computing?",
            self.documents,
        )

        self.assertTrue(result["abstained"])


if __name__ == "__main__":
    unittest.main()
