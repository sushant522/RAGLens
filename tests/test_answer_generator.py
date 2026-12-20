import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from src.generation.answer_generator import ABSTENTION, AnswerGenerator


class TestAnswerGenerator(unittest.TestCase):
    def setUp(self):
        self.client = MagicMock()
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
        self.generator = AnswerGenerator(
            provider="groq",
            model_name="openai/gpt-oss-120b",
            api_key="test-api-key",
            client=self.client,
            max_retries=0,
        )

    def set_response(self, answer):
        self.client.chat.completions.create.return_value = SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(content=answer),
                    finish_reason="stop",
                )
            ]
        )

    def test_successful_answer_generation(self):
        self.set_response("Machine learning is a subset of AI [1].")
        result = self.generator.generate_answer(
            "What is machine learning?", self.documents
        )
        self.assertIn("Machine learning", result["answer"])
        self.assertEqual(len(result["sources"]), 1)
        self.assertFalse(result["abstained"])
        self.assertEqual(result["model"], "openai/gpt-oss-120b")
        self.assertEqual(result["provider"], "groq")
        self.client.chat.completions.create.assert_called_once()

    def test_gpt_oss_uses_completion_token_parameter(self):
        self.set_response("Answer [1].")
        self.generator.generate_answer("Question?", self.documents)
        kwargs = self.client.chat.completions.create.call_args.kwargs
        self.assertIn("max_completion_tokens", kwargs)
        self.assertGreaterEqual(kwargs["max_completion_tokens"], 512)
        self.assertNotIn("max_tokens", kwargs)

    def test_empty_retrieved_documents_abstain_without_api_call(self):
        result = self.generator.generate_answer("Question?", [])
        self.assertEqual(result["answer"], ABSTENTION)
        self.assertTrue(result["abstained"])
        self.assertEqual(result["sources"], [])
        self.client.chat.completions.create.assert_not_called()

    def test_blank_documents_are_ignored(self):
        self.set_response("Answer [1].")
        documents = [{"text": "   ", "metadata": {}}, self.documents[0]]
        result = self.generator.generate_answer("Question?", documents)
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
                "Question?", [{"text": 123, "metadata": {}}]
            )

    def test_invalid_document_metadata_type(self):
        with self.assertRaises(TypeError):
            self.generator.generate_answer(
                "Question?", [{"text": "Some text", "metadata": "invalid"}]
            )

    def test_invalid_max_tokens(self):
        with self.assertRaises(ValueError):
            AnswerGenerator(
                api_key="test-key",
                client=self.client,
                max_output_tokens=0,
            )

    def test_missing_groq_token_configuration(self):
        with patch.dict("os.environ", {}, clear=True):
            with patch("src.generation.answer_generator.load_dotenv"):
                with self.assertRaisesRegex(ValueError, "GROQ_API_KEY"):
                    AnswerGenerator(provider="groq")

    def test_non_groq_provider_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "Groq generation only"):
            AnswerGenerator(provider="gemini", api_key="test-key", client=self.client)

    def test_empty_model_response_raises(self):
        self.client.chat.completions.create.return_value = SimpleNamespace(choices=[])
        with self.assertRaisesRegex(RuntimeError, "no visible message text"):
            self.generator.generate_answer("Question?", self.documents)

    def test_source_metadata_is_preserved(self):
        self.set_response("Answer [1].")
        result = self.generator.generate_answer("Question?", self.documents)
        source = result["sources"][0]
        self.assertEqual(source["citation_id"], "[1]")
        self.assertEqual(source["source"], "ml_notes.pdf")
        self.assertEqual(source["page"], 2)
        self.assertEqual(source["chunk_id"], "chunk_1")
        self.assertEqual(source["score"], 0.92)

    def test_abstention_response_is_detected(self):
        self.set_response(ABSTENTION)
        result = self.generator.generate_answer("Question?", self.documents)
        self.assertTrue(result["abstained"])

    def test_groq_streaming(self):
        self.client.chat.completions.create.return_value = [
            SimpleNamespace(
                choices=[
                    SimpleNamespace(delta=SimpleNamespace(content="Answer [1]."))
                ]
            )
        ]
        answer = "".join(self.generator.stream_answer("Question?", self.documents))
        self.assertEqual(answer, "Answer [1].")

    def test_transient_error_is_retried(self):
        self.client.chat.completions.create.side_effect = [
            RuntimeError("503 service unavailable"),
            SimpleNamespace(
                choices=[
                    SimpleNamespace(
                        message=SimpleNamespace(content="Recovered answer [1]."),
                        finish_reason="stop",
                    )
                ]
            ),
        ]
        generator = AnswerGenerator(
            provider="groq",
            api_key="test-key",
            client=self.client,
            max_retries=1,
            retry_backoff_seconds=0,
        )
        with patch("src.generation.answer_generator.time.sleep"):
            result = generator.generate_answer("Question?", self.documents)
        self.assertIn("Recovered answer", result["answer"])
        self.assertEqual(self.client.chat.completions.create.call_count, 2)


if __name__ == "__main__":
    unittest.main()
