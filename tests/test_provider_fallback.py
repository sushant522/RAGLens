import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from src.generation.answer_generator import AnswerGenerator


DOCS = [{"text": "Water use fell by 14%.", "metadata": {"source": "water.pdf", "page": 2}}]


class TestProviderFallback(unittest.TestCase):
    def test_groq_non_streaming_answer(self):
        client = MagicMock()
        client.chat.completions.create.return_value.choices = [
            SimpleNamespace(message=SimpleNamespace(content="Water use fell by 14% [1]."))
        ]
        generator = AnswerGenerator(provider="groq", api_key="test", client=client)
        result = generator.generate_answer("How much did water use fall?", DOCS)
        self.assertIn("14%", result["answer"])
        self.assertEqual(result["provider"], "groq")
        self.assertEqual(result["model"], "openai/gpt-oss-120b")

    def test_groq_streaming_answer(self):
        client = MagicMock()
        client.chat.completions.create.return_value = [
            SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content="14% [1]."))])
        ]
        generator = AnswerGenerator(provider="groq", api_key="test", client=client)
        self.assertEqual("".join(generator.stream_answer("Question?", DOCS)), "14% [1].")

    def test_gemini_retries_transient_failure(self):
        client = MagicMock()
        client.models.generate_content.side_effect = [
            RuntimeError("503 service unavailable"),
            SimpleNamespace(text="Water use fell by 14% [1]."),
        ]
        generator = AnswerGenerator(api_key="test", client=client, max_retries=1,
                                    retry_backoff_seconds=0)
        with patch("src.generation.answer_generator.time.sleep"):
            result = generator.generate_answer("Question?", DOCS)
        self.assertIn("14%", result["answer"])
        self.assertEqual(client.models.generate_content.call_count, 2)

    def test_no_retry_for_authentication_failure(self):
        client = MagicMock()
        client.models.generate_content.side_effect = RuntimeError("401 unauthorized")
        generator = AnswerGenerator(api_key="test", client=client, max_retries=2)
        with self.assertRaisesRegex(RuntimeError, "authentication failed"):
            generator.generate_answer("Question?", DOCS)
        client.models.generate_content.assert_called_once()


if __name__ == "__main__":
    unittest.main()
