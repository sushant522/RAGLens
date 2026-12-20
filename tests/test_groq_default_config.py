import os
import unittest
from unittest.mock import MagicMock, patch

from src.generation.answer_generator import AnswerGenerator


class TestGroqDefaultConfiguration(unittest.TestCase):
    def test_groq_is_default_provider_and_model(self):
        with patch.dict(os.environ, {
            "LLM_PROVIDER": "groq",
            "GROQ_MODEL": "openai/gpt-oss-120b",
        }, clear=True):
            generator = AnswerGenerator(api_key="test-key", client=MagicMock())
        self.assertEqual(generator.provider, "groq")
        self.assertEqual(generator.model_name, "openai/gpt-oss-120b")

    def test_groq_is_fallback_when_provider_env_is_missing(self):
        with patch.dict(os.environ, {"GROQ_MODEL": "openai/gpt-oss-120b"}, clear=True):
            generator = AnswerGenerator(api_key="test-key", client=MagicMock())
        self.assertEqual(generator.provider, "groq")
        self.assertEqual(generator.model_name, "openai/gpt-oss-120b")


if __name__ == "__main__":
    unittest.main()
