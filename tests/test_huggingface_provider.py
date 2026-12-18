import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock

from src.generation.answer_generator import AnswerGenerator


DOCS = [{
    "text": "The report measured 91% classification accuracy.",
    "metadata": {"source": "trial.pdf", "page": 1},
}]


class TestHuggingFaceProvider(unittest.TestCase):
    def setUp(self):
        self.client = MagicMock()
        self.generator = AnswerGenerator(
            provider="huggingface",
            model_name="test-org/test-instruct-model",
            api_key="hf_test_token",
            client=self.client,
            max_retries=0,
        )

    def test_non_streaming_generation(self):
        self.client.chat_completion.return_value = SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content="The accuracy was 91% [1]."))]
        )
        result = self.generator.generate_answer("What was the accuracy?", DOCS)
        self.assertIn("91%", result["answer"])
        self.assertEqual(result["provider"], "huggingface")
        self.client.chat_completion.assert_called_once()

    def test_streaming_generation(self):
        self.client.chat_completion.return_value = [
            SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content="91% [1]."))])
        ]
        answer = "".join(self.generator.stream_answer("What was the accuracy?", DOCS))
        self.assertEqual(answer, "91% [1].")

    def test_missing_model_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "HF_MODEL"):
            AnswerGenerator(provider="huggingface", api_key="hf_test_token", client=self.client, model_name="")


if __name__ == "__main__":
    unittest.main()
