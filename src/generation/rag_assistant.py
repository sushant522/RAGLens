import inspect
import time
from pathlib import Path
from typing import Any, Iterator

from src.retrieval.vector_store import VectorStore


ABSTENTION = "I cannot answer this question from the provided documents."


def _build_sources(retrieved_documents: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Build citation metadata independently of the generator for testability."""
    sources = []
    for document in retrieved_documents:
        if not isinstance(document, dict):
            continue
        text = document.get("text", "")
        if not isinstance(text, str) or not text.strip():
            continue
        metadata = document.get("metadata", {})
        if not isinstance(metadata, dict):
            metadata = {}
        sources.append({
            "citation_id": f"[{len(sources) + 1}]",
            "source": metadata.get("source", "Unknown source"),
            "page": metadata.get("page"),
            "chunk_id": metadata.get("chunk_id"),
            "score": document.get("score"),
            "text": text.strip(),
        })
    return sources


class RAGAssistant:
    """Retrieve document evidence and generate a grounded answer."""

    def __init__(
        self,
        vector_store: VectorStore,
        embedding_pipeline: Any,
        answer_generator: Any,
        top_k: int = 5,
        retrieval_mode: str = "hybrid",
    ):
        if top_k <= 0:
            raise ValueError("top_k must be greater than zero.")
        self.vector_store = vector_store
        self.embedding_pipeline = embedding_pipeline
        self.answer_generator = answer_generator
        self.top_k = top_k
        if retrieval_mode not in {"semantic", "hybrid"}:
            raise ValueError("retrieval_mode must be 'semantic' or 'hybrid'.")
        self.retrieval_mode = retrieval_mode

    def stream(self, question: str) -> Iterator[dict[str, Any]]:
        if not isinstance(question, str) or not question.strip():
            raise ValueError("Question cannot be empty.")

        total_started = time.perf_counter()
        embedding_started = time.perf_counter()
        query_embedding = self.embedding_pipeline.embedder.generate_query_embedding(question)
        embedding_time = time.perf_counter() - embedding_started

        retrieval_started = time.perf_counter()
        if self.retrieval_mode == "hybrid":
            retrieved_documents = self.vector_store.hybrid_search(
                question, query_embedding, top_k=self.top_k
            )
        else:
            retrieved_documents = self.vector_store.search(query_embedding, top_k=self.top_k)
        retrieval_time = time.perf_counter() - retrieval_started
        sources = _build_sources(retrieved_documents)

        if not sources:
            result = {
                "question": question,
                "answer": ABSTENTION,
                "sources": [],
                "retrieved_documents": retrieved_documents,
                "abstained": True,
                "model": getattr(self.answer_generator, "model_name", None),
                "timings": {
                    "embedding_seconds": embedding_time,
                    "retrieval_seconds": retrieval_time,
                    "generation_seconds": 0.0,
                    "total_seconds": time.perf_counter() - total_started,
                },
            }
            yield {"type": "complete", "result": result}
            return

        yield {
            "type": "retrieval_complete",
            "sources": sources,
            "retrieved_documents": retrieved_documents,
            "embedding_seconds": embedding_time,
            "retrieval_seconds": retrieval_time,
        }

        generation_started = time.perf_counter()
        answer_parts = []

        # Use true token streaming when the real generator implements it.
        stream_method = inspect.getattr_static(
            self.answer_generator.__class__, "stream_answer", None
        )
        if callable(stream_method):
            for piece in self.answer_generator.stream_answer(question, retrieved_documents):
                if piece:
                    answer_parts.append(str(piece))
                    yield {"type": "token", "text": str(piece)}
            generation_time = time.perf_counter() - generation_started
            answer = "".join(answer_parts).strip()
            model = getattr(self.answer_generator, "model_name", None)
        else:
            # Compatibility path for mocks and older generator implementations.
            generated = self.answer_generator.generate_answer(question, retrieved_documents)
            generation_time = time.perf_counter() - generation_started
            answer = str(generated.get("answer", "")).strip()
            sources = generated.get("sources") or sources
            model = generated.get("model", getattr(self.answer_generator, "model_name", None))
            if answer:
                yield {"type": "token", "text": answer}

        result = {
            "question": question,
            "answer": answer or ABSTENTION,
            "sources": sources,
            "retrieved_documents": retrieved_documents,
            "abstained": (
                bool(generated.get("abstained", False))
                if "generated" in locals()
                else ABSTENTION.lower() in answer.lower()
            ),
            "model": model,
            "timings": {
                "embedding_seconds": embedding_time,
                "retrieval_seconds": retrieval_time,
                "generation_seconds": generation_time,
                "total_seconds": time.perf_counter() - total_started,
            },
        }
        yield {"type": "complete", "result": result}

    def ask(self, question: str) -> dict[str, Any]:
        for event in self.stream(question):
            if event["type"] == "complete":
                return event["result"]
        raise RuntimeError("RAG stream ended without a result.")

    @classmethod
    def from_saved_index(
        cls,
        directory: str | Path,
        embedding_pipeline: Any,
        answer_generator: Any,
        top_k: int = 5,
        retrieval_mode: str = "hybrid",
    ) -> "RAGAssistant":
        vector_store = VectorStore.load(
            directory,
            dimension=embedding_pipeline.embedder.embedding_dimension,
        )
        return cls(vector_store, embedding_pipeline, answer_generator, top_k, retrieval_mode)
