"""Evidence-grounded generation with Gemini and Groq provider support."""
import os
import random
import time
from typing import Any, Iterator

from dotenv import load_dotenv

ABSTENTION = "I cannot answer this question from the provided documents."
SYSTEM_INSTRUCTION = (
    "You are RAGLens, an evidence-grounded assistant. Answer ONLY from the supplied "
    "document evidence. Cite factual claims using source IDs such as [1]. Never invent "
    "facts or use outside knowledge. If the evidence does not answer the question, reply "
    f"exactly: {ABSTENTION}"
)


class AnswerGenerator:
    def __init__(
        self,
        model_name: str | None = None,
        api_key: str | None = None,
        client: Any | None = None,
        max_output_tokens: int = 256,
        temperature: float = 0.1,
        request_timeout_ms: int | None = None,
        provider: str | None = None,
        max_retries: int = 2,
        retry_backoff_seconds: float = 1.5,
    ):
        load_dotenv()
        self.provider = (provider or "gemini").strip().lower()
        if self.provider not in {"gemini", "groq", "huggingface"}:
            raise ValueError("LLM_PROVIDER must be 'groq', 'gemini', or 'huggingface'.")
        if self.provider == "groq":
            default_model = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")
            env_key = "GROQ_API_KEY"
        elif self.provider == "huggingface":
            default_model = os.getenv("HF_MODEL", "")
            env_key = "HF_TOKEN"
        else:
            default_model = os.getenv("GEMINI_MODEL", "gemini-3.8-flash")
            env_key = "GEMINI_API_KEY"
        self.model_name = model_name or default_model
        if self.provider == "huggingface" and not self.model_name:
            raise ValueError("HF_MODEL is missing. Set a Hugging Face Inference API model in .env.")
        self.api_key = api_key or os.getenv(env_key)
        if not self.api_key:
            raise ValueError(f"{env_key} is missing. Add it to your .env file.")
        self.max_output_tokens = max_output_tokens
        self.temperature = temperature
        self.request_timeout_ms = request_timeout_ms or int(os.getenv("LLM_REQUEST_TIMEOUT_MS", "90000"))
        self.max_retries = max_retries
        self.retry_backoff_seconds = retry_backoff_seconds
        self._client_injected = client is not None
        self.client = client or self._make_client()
        self.last_generation_time_seconds = 0.0
        if self.max_output_tokens < 1 or self.request_timeout_ms < 1 or self.max_retries < 0:
            raise ValueError("Token limit and timeout must be positive; retries cannot be negative.")

    def _make_client(self):
        if self.provider == "groq":
            try:
                from groq import Groq
            except ImportError as exc:
                raise RuntimeError("Groq SDK missing. Install with: python -m pip install groq") from exc
            return Groq(api_key=self.api_key, timeout=self.request_timeout_ms / 1000, max_retries=0)
        if self.provider == "huggingface":
            try:
                from huggingface_hub import InferenceClient
            except ImportError as exc:
                raise RuntimeError("Hugging Face Hub SDK missing. Install with: python -m pip install huggingface-hub") from exc
            return InferenceClient(model=self.model_name, token=self.api_key, timeout=self.request_timeout_ms / 1000)
        try:
            from google import genai
            from google.genai import types
        except ImportError as exc:
            raise RuntimeError("Gemini SDK missing. Install with: python -m pip install google-genai") from exc
        return genai.Client(
            api_key=self.api_key,
            http_options=types.HttpOptions(
                timeout=self.request_timeout_ms,
                retry_options=types.HttpRetryOptions(attempts=1),
            ),
        )

    @staticmethod
    def prepare_context(retrieved_documents: list[dict[str, Any]]) -> tuple[str, list[dict[str, Any]]]:
        if not isinstance(retrieved_documents, list):
            raise TypeError("Retrieved documents must be a list.")
        parts, sources = [], []
        for doc in retrieved_documents:
            if not isinstance(doc, dict) or not isinstance(doc.get("text", ""), str):
                raise TypeError("Each retrieved document must be a dictionary with string text.")
            text = doc.get("text", "").strip()
            if not text:
                continue
            metadata = doc.get("metadata", {})
            if not isinstance(metadata, dict):
                raise TypeError("Document metadata must be a dictionary.")
            cid = f"[{len(sources) + 1}]"
            source = metadata.get("source", "Unknown source")
            page = metadata.get("page")
            parts.append(f"{cid}\nSource: {source}\nPage: {page or 'Unknown'}\nEvidence:\n{text}")
            sources.append({
                "citation_id": cid, "source": source, "page": page,
                "chunk_id": metadata.get("chunk_id"), "score": doc.get("score"), "text": text,
            })
        return "\n\n---\n\n".join(parts), sources

    def _prompt(self, question: str, context: str) -> str:
        return f"Document evidence:\n{context}\n\nQuestion: {question}\n\nAnswer only from evidence and cite claims."

    @staticmethod
    def _transient(exc: Exception) -> bool:
        s = str(exc).lower()
        return any(x in s for x in ("408", "429", "500", "502", "503", "504", "529",
                                    "timeout", "timed out", "temporarily unavailable",
                                    "overloaded", "connection reset", "connection error"))

    def _delay(self, attempt: int):
        time.sleep(self.retry_backoff_seconds * (2 ** attempt) + random.uniform(0, 0.3))

    def _friendly_error(self, exc: Exception) -> RuntimeError:
        s = str(exc).lower()
        if "429" in s or "rate limit" in s or "resource exhausted" in s:
            return RuntimeError(f"{self.provider.title()} rate limit/quota reached. Check provider usage and retry later.")
        if any(x in s for x in ("503", "500", "502", "504", "529", "overloaded")):
            return RuntimeError(f"{self.provider.title()} service is temporarily unavailable after retries. Your local index is safe.")
        if "timeout" in s or "timed out" in s or "deadline_exceeded" in s:
            return RuntimeError(f"{self.provider.title()} request timed out after {self.request_timeout_ms // 1000}s. Your local index is safe.")
        if "401" in s or "403" in s or "unauthorized" in s:
            key_name = {"groq": "GROQ_API_KEY", "gemini": "GEMINI_API_KEY", "huggingface": "HF_TOKEN"}.get(self.provider, "API key")
            return RuntimeError(f"{self.provider.title()} authentication failed (permission denied). Check {key_name}.")
        return RuntimeError(f"{self.provider.title()} request failed: {exc}")

    def _gemini_generate(self, prompt: str):
        config = None
        try:
            from google.genai import types
            config = types.GenerateContentConfig(
                system_instruction=SYSTEM_INSTRUCTION,
                temperature=self.temperature,
                max_output_tokens=self.max_output_tokens,
            )
        except ImportError:
            if not self._client_injected:
                raise
        kwargs = {"model": self.model_name, "contents": prompt}
        if config is not None:
            kwargs["config"] = config
        return self.client.models.generate_content(**kwargs)

    def _huggingface_generate(self, prompt: str, stream: bool = False):
        return self.client.chat_completion(
            messages=[
                {"role": "system", "content": SYSTEM_INSTRUCTION},
                {"role": "user", "content": prompt},
            ],
            max_tokens=max(self.max_output_tokens, 256),
            temperature=self.temperature,
            stream=stream,
        )

    def _groq_generate(self, prompt: str, stream: bool = False):
        return self.client.chat.completions.create(
            model=self.model_name,
            messages=[
                {"role": "system", "content": SYSTEM_INSTRUCTION},
                {"role": "user", "content": prompt},
            ],
            temperature=self.temperature,
            # GPT-OSS uses reasoning tokens within the completion budget.
            # Use the current Groq parameter and reserve enough room for visible text.
            max_completion_tokens=max(self.max_output_tokens, 512),
            stream=stream,
        )

    @staticmethod
    def _response_text(response: Any) -> str:
        # Prefer SDK convenience property, then inspect candidates/parts for Gemini.
        text = getattr(response, "text", None)
        if isinstance(text, str) and text.strip():
            return text.strip()
        for candidate in getattr(response, "candidates", None) or []:
            content = getattr(candidate, "content", None)
            for part in getattr(content, "parts", None) or []:
                value = getattr(part, "text", None)
                if value:
                    return str(value).strip()
        return ""

    def generate_answer(self, question: str, retrieved_documents: list[dict[str, Any]]) -> dict[str, Any]:
        if not isinstance(question, str) or not question.strip():
            raise ValueError("Question cannot be empty.")
        context, sources = self.prepare_context(retrieved_documents)
        if not sources:
            return {"answer": ABSTENTION, "sources": [], "abstained": True, "model": self.model_name,
                    "provider": self.provider, "generation_time_seconds": 0.0}
        prompt = self._prompt(question.strip(), context)
        started = time.perf_counter()
        answer = ""
        try:
            for attempt in range(self.max_retries + 1):
                try:
                    if self.provider == "gemini":
                        response = self._gemini_generate(prompt)
                        answer = self._response_text(response)
                        if not answer:
                            reasons = []
                            feedback = getattr(response, "prompt_feedback", None)
                            if feedback is not None:
                                reasons.append(f"prompt_block_reason={getattr(feedback, 'block_reason', None)}")
                            for c in getattr(response, "candidates", None) or []:
                                reasons.append(f"finish_reason={getattr(c, 'finish_reason', None)}")
                            raise RuntimeError("Gemini returned no text. " + "; ".join(reasons))
                    elif self.provider == "groq":
                        response = self._groq_generate(prompt)
                        choices = getattr(response, "choices", []) or []
                        answer = (getattr(getattr(choices[0], "message", None), "content", None) or "").strip() if choices else ""
                        if not answer:
                            finish_reasons = [str(getattr(choice, "finish_reason", None)) for choice in choices]
                            raise RuntimeError(
                                "Groq returned no visible message text. "
                                f"choices={len(choices)}, finish_reasons={finish_reasons}. "
                                "For reasoning models, check completion-token budget and response content."
                            )
                    else:
                        response = self._huggingface_generate(prompt)
                        choices = getattr(response, "choices", []) or []
                        answer = (getattr(getattr(choices[0], "message", None), "content", None) or "").strip() if choices else ""
                        if not answer:
                            raise RuntimeError("Hugging Face Inference API returned no visible message text.")
                    break
                except Exception as exc:
                    if attempt >= self.max_retries or not self._transient(exc):
                        raise self._friendly_error(exc) from exc
                    self._delay(attempt)
        finally:
            self.last_generation_time_seconds = time.perf_counter() - started
        abstained = "i cannot answer this question from the provided documents" in answer.lower()
        return {"answer": answer, "sources": sources, "abstained": abstained,
                "model": self.model_name, "provider": self.provider,
                "generation_time_seconds": self.last_generation_time_seconds}

    def stream_answer(self, question: str, retrieved_documents: list[dict[str, Any]]) -> Iterator[str]:
        if not isinstance(question, str) or not question.strip():
            raise ValueError("Question cannot be empty.")
        context, sources = self.prepare_context(retrieved_documents)
        if not sources:
            yield ABSTENTION
            return
        prompt = self._prompt(question.strip(), context)
        started = time.perf_counter()
        try:
            for attempt in range(self.max_retries + 1):
                emitted = False
                try:
                    if self.provider in {"groq", "huggingface"}:
                        stream = (self._groq_generate(prompt, stream=True) if self.provider == "groq"
                                  else self._huggingface_generate(prompt, stream=True))
                        for chunk in stream:
                            choices = getattr(chunk, "choices", []) or []
                            if choices:
                                delta = getattr(choices[0], "delta", None)
                                piece = getattr(delta, "content", None) if delta is not None else None
                                if piece:
                                    emitted = True
                                    yield piece
                    else:
                        stream = self.client.models.generate_content_stream(
                            model=self.model_name, contents=prompt,
                            config=self._gemini_config(),
                        )
                        for chunk in stream:
                            piece = getattr(chunk, "text", None)
                            if piece:
                                emitted = True
                                yield piece
                    if not emitted:
                        raise RuntimeError(
                            f"{self.provider.title()} returned no visible streaming text. "
                            "The model may have used its completion budget for reasoning tokens."
                        )
                    return
                except Exception as exc:
                    # Never restart after exposing partial output to the user.
                    if emitted or attempt >= self.max_retries or not self._transient(exc):
                        raise self._friendly_error(exc) from exc
                    self._delay(attempt)
        finally:
            self.last_generation_time_seconds = time.perf_counter() - started

    def _gemini_config(self):
        from google.genai import types
        return types.GenerateContentConfig(
            system_instruction=SYSTEM_INSTRUCTION,
            temperature=self.temperature,
            max_output_tokens=self.max_output_tokens,
        )
