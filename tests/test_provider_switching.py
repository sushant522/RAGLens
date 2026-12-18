import unittest
from unittest.mock import MagicMock

from src.generation.answer_generator import AnswerGenerator


class TestGroqProvider(unittest.TestCase):
    def setUp(self):
        self.client = MagicMock()
        self.client.chat.completions.create.return_value.choices = [
            MagicMock(message=MagicMock(content="The answer is 14% [1]."))
        ]
        self.docs = [{
            "text": "Average household water use decreased by 14%.",
            "metadata": {"source": "water.pdf", "page": 2, "chunk_id": "c1"},
            "score": 0.91,
        }]

    def test_groq_generation(self):
        generator = AnswerGenerator(
            provider="groq", model_name="openai/gpt-oss-120b",
            api_key="test-key", client=self.client, max_retries=0,
        )
        result = generator.generate_answer("What was the reduction?", self.docs)
        self.assertIn("14%", result["answer"])
        self.assertEqual(result["provider"], "groq")
        self.assertEqual(result["sources"][0]["page"], 2)
        self.client.chat.completions.create.assert_called_once()


    def test_gpt_oss_uses_completion_token_parameter(self):
        generator = AnswerGenerator(
            provider="groq", model_name="openai/gpt-oss-120b",
            api_key="test-key", client=self.client, max_retries=0,
            max_output_tokens=256,
        )
        generator.generate_answer("Question?", self.docs)
        kwargs = self.client.chat.completions.create.call_args.kwargs
        self.assertIn("max_completion_tokens", kwargs)
        self.assertGreaterEqual(kwargs["max_completion_tokens"], 512)
        self.assertNotIn("max_tokens", kwargs)

    def test_groq_empty_response_raises(self):
        self.client.chat.completions.create.return_value.choices = []
        generator = AnswerGenerator(
            provider="groq", api_key="test-key", client=self.client, max_retries=0,
        )
        with self.assertRaises(RuntimeError):
            generator.generate_answer("Question?", self.docs)


    def test_groq_retries_transient_server_error(self):
        self.client.chat.completions.create.side_effect = [
            RuntimeError("503 service unavailable"),
            MagicMock(choices=[MagicMock(message=MagicMock(content="Recovered answer [1]."))]),
        ]
        generator = AnswerGenerator(
            provider="groq", api_key="test-key", client=self.client,
            max_retries=1, retry_backoff_seconds=0,
        )
        result = generator.generate_answer("Question?", self.docs)
        self.assertIn("Recovered answer", result["answer"])
        self.assertEqual(self.client.chat.completions.create.call_count, 2)


if __name__ == "__main__":
    unittest.main()
