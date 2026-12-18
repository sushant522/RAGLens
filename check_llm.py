"""Test the configured RAGLens text-generation provider without revealing credentials."""
import os
from dotenv import load_dotenv
from src.generation.answer_generator import AnswerGenerator

def main():
    load_dotenv(override=True)
    provider = os.getenv("LLM_PROVIDER", "groq").lower()
    key_name = "GROQ_API_KEY" if provider == "groq" else "GEMINI_API_KEY"
    if not os.getenv(key_name):
        print(f"Provider connection: FAILED\nReason: {key_name} is missing from .env.")
        raise SystemExit(1)
    try:
        generator = AnswerGenerator(provider=provider, max_output_tokens=512, max_retries=1)
        # Use the same provider implementation as the app; this is a live request.
        result = generator.generate_answer(
            "Reply with exactly the word CONNECTED.",
            [{"text": "This is a connection test.", "metadata": {"source": "diagnostic", "page": 1}}],
        )
        print("Provider connection: SUCCESS")
        print("Provider:", result["provider"])
        print("Model:", result["model"])
        print("Response:", result["answer"][:300])
        print("Latency seconds:", round(result["generation_time_seconds"], 2))
    except Exception as exc:
        print("Provider connection: FAILED")
        print("Reason:", str(exc))
        raise SystemExit(1)

if __name__ == "__main__":
    main()
