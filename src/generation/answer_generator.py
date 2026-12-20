"""Groq-powered, evidence-grounded answer generation for RAGLens."""
from __future__ import annotations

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
    """Generate cited answers using the configured Groq chat-completion model."""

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
        self.provider = (provider or os.getenv("LLM_PROVIDER", "groq")).strip().lower()
        if self.provider != "groq":
            raise ValueError(
                "RAGLens submission uses Groq generation only. Set LLM_PROVIDER=groq."
            )

        self.model_name = model_name or os.getenv(
            "GROQ_MODEL", "openai/gpt-oss-120b"
        )
        self.api_key = api_key or os.getenv("GROQ_API_KEY")
        if not self.api_key and client is None:
            raise ValueError("GROQ_API_KEY is missing. Add it to your .env file.")

        self.max_output_tokens = max_output_tokens
        self.temperature = temperature
        self.request_timeout_ms = request_timeout_ms or int(
            os.getenv("LLM_REQUEST_TIMEOUT_MS", "90000")
        )
        self.max_retries = max_retries
        self.retry_backoff_seconds = retry_backoff_seconds
        self.client = client or self._make_client()
        self.last_generation_time_seconds = 0.0

        if (
            self.max_output_tokens < 1
            or self.request_timeout_ms < 1
            or self.max_retries < 0
        ):
            raise ValueError(
                "Token limit and timeout must be positive; retries cannot be negative."
            )

    def _make_client(self):
        try:
            from groq import Groq
        except ImportError as exc:
            raise RuntimeError(
                "Groq SDK missing. Install with: python -m pip install groq"
            ) from exc

        return Groq(
            api_key=self.api_key,
            timeout=self.request_timeout_ms / 1000,
            max_retries=0,
        )

    @staticmethod
    def prepare_context(
        retrieved_documents: list[dict[str, Any]],
    ) -> tuple[str, list[dict[str, Any]]]:
        if not isinstance(retrieved_documents, list):
            raise TypeError("Retrieved documents must be a list.")

        parts: list[str] = []
        sources: list[dict[str, Any]] = []

        for document in retrieved_documents:
            if not isinstance(document, dict) or not isinstance(
                document.get("text", ""), str
            ):
                raise TypeError(
                    "Each retrieved document must be a dictionary with string text."
                )

            text = document.get("text", "").strip()
            if not text:
                continue

            metadata = document.get("metadata", {})
            if not isinstance(metadata, dict):
                raise TypeError("Document metadata must be a dictionary.")

            citation_id = f"[{len(sources) + 1}]"
            source = metadata.get("source", "Unknown source")
            page = metadata.get("page")

            parts.append(
                f"{citation_id}\nSource: {source}\nPage: {page or 'Unknown'}"
                f"\nEvidence:\n{text}"
            )
            sources.append(
                {
                    "citation_id": citation_id,
                    "source": source,
                    "page": page,
                    "chunk_id": metadata.get("chunk_id"),
                    "score": document.get("score"),
                    "text": text,
                }
            )

        return "\n\n---\n\n".join(parts), sources

    @staticmethod
    def _prompt(question: str, context: str) -> str:
        return (
            f"Document evidence:\n{context}\n\nQuestion: {question}\n\n"
            "Answer only from evidence and cite claims."
        )

    @staticmethod
    def _is_transient(error: Exception) -> bool:
        message = str(error).lower()
        return any(
            marker in message
            for marker in (
                "408", "429", "500", "502", "503", "504", "529",
                "timeout", "timed out", "temporarily unavailable",
                "overloaded", "connection reset", "connection error",
            )
        )

    def _delay(self, attempt: int) -> None:
        delay = self.retry_backoff_seconds * (2 ** attempt)
        time.sleep(delay + random.uniform(0, 0.3))

    @staticmethod
    def _exception_details(error: Exception) -> str:
        """Expose useful HTTP diagnostics without exposing request credentials."""
        details: list[str] = []
        status_code = getattr(error, "status_code", None)
        if status_code is not None:
            details.append(f"HTTP status={status_code}")

        body = getattr(error, "body", None)
        if body is not None:
            details.append(f"response_body={body!r}")

        response = getattr(error, "response", None)
        if response is not None:
            response_status = getattr(response, "status_code", None)
            if response_status is not None and response_status != status_code:
                details.append(f"response_status={response_status}")
            try:
                response_text = response.text
                if response_text:
                    details.append(f"response_text={response_text[:4000]}")
            except Exception:
                pass

        return "; ".join(details) if details else str(error)

    def _friendly_error(self, error: Exception) -> RuntimeError:
        message = str(error).lower()
        details = self._exception_details(error)

        if "429" in message or "rate limit" in message or "resource exhausted" in message:
            return RuntimeError(
                f"Groq rate limit/quota reached. Provider details: {details}"
            )
        if any(code in message for code in ("503", "500", "502", "504", "529", "overloaded")):
            return RuntimeError(
                f"Groq service is temporarily unavailable. Provider details: {details}. "
                "Your local index is safe."
            )
        if "timeout" in message or "timed out" in message or "deadline_exceeded" in message:
            return RuntimeError(
                f"Groq request timed out after {self.request_timeout_ms // 1000}s. "
                "Your local index is safe."
            )
        if "401" in message or "403" in message or "unauthorized" in message:
            return RuntimeError(
                "Groq authentication failed. Check GROQ_API_KEY. "
                f"Provider details: {details}"
            )
        return RuntimeError(f"Groq request failed. Provider details: {details}")

    def _generate(self, prompt: str, stream: bool = False):
        return self.client.chat.completions.create(
            model=self.model_name,
            messages=[
                {"role": "system", "content": SYSTEM_INSTRUCTION},
                {"role": "user", "content": prompt},
            ],
            temperature=self.temperature,
            # GPT-OSS uses reasoning tokens within the completion budget.
            max_completion_tokens=max(self.max_output_tokens, 512),
            stream=stream,
        )

    @staticmethod
    def _extract_answer(response: Any) -> str:
        choices = getattr(response, "choices", []) or []
        if not choices:
            return ""
        message = getattr(choices[0], "message", None)
        content = getattr(message, "content", None)
        return content.strip() if isinstance(content, str) else ""

    def generate_answer(
        self,
        question: str,
        retrieved_documents: list[dict[str, Any]],
    ) -> dict[str, Any]:
        if not isinstance(question, str) or not question.strip():
            raise ValueError("Question cannot be empty.")

        context, sources = self.prepare_context(retrieved_documents)
        if not sources:
            return {
                "answer": ABSTENTION,
                "sources": [],
                "abstained": True,
                "model": self.model_name,
                "provider": self.provider,
                "generation_time_seconds": 0.0,
            }

        prompt = self._prompt(question.strip(), context)
        started = time.perf_counter()
        response = None

        try:
            for attempt in range(self.max_retries + 1):
                try:
                    response = self._generate(prompt)
                    answer = self._extract_answer(response)
                    if not answer:
                        choices = getattr(response, "choices", []) or []
                        finish_reasons = [
                            str(getattr(choice, "finish_reason", None))
                            for choice in choices
                        ]
                        raise RuntimeError(
                            "Groq returned no visible message text. "
                            f"choices={len(choices)}, finish_reasons={finish_reasons}. "
                            "For reasoning models, check the completion-token budget."
                        )
                    break
                except Exception as error:
                    if attempt >= self.max_retries or not self._is_transient(error):
                        raise self._friendly_error(error) from error
                    self._delay(attempt)
            else:
                raise RuntimeError("Groq generation did not return an answer.")
        finally:
            self.last_generation_time_seconds = time.perf_counter() - started

        abstained = ABSTENTION.lower() in answer.lower()
        return {
            "answer": answer,
            "sources": sources,
            "abstained": abstained,
            "model": self.model_name,
            "provider": self.provider,
            "generation_time_seconds": self.last_generation_time_seconds,
        }

    def stream_answer(
        self,
        question: str,
        retrieved_documents: list[dict[str, Any]],
    ) -> Iterator[str]:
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
                    stream = self._generate(prompt, stream=True)
                    for chunk in stream:
                        choices = getattr(chunk, "choices", []) or []
                        if not choices:
                            continue
                        delta = getattr(choices[0], "delta", None)
                        piece = getattr(delta, "content", None) if delta else None
                        if piece:
                            emitted = True
                            yield piece

                    if not emitted:
                        raise RuntimeError(
                            "Groq returned no visible streaming text. "
                            "The model may have used its completion budget for reasoning."
                        )
                    return
                except Exception as error:
                    # Never restart a stream after exposing partial output.
                    if emitted or attempt >= self.max_retries or not self._is_transient(error):
                        raise self._friendly_error(error) from error
                    self._delay(attempt)
        finally:
            self.last_generation_time_seconds = time.perf_counter() - started
