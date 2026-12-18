
from pathlib import Path
from typing import Any
import math
import re
from collections import Counter

import faiss
import numpy as np


class VectorStore:
    """Store and retrieve document chunks using FAISS."""

    def __init__(self, dimension: int = 384):
        if dimension <= 0:
            raise ValueError("Dimension must be greater than zero.")

        self.dimension = dimension
        self.index = faiss.IndexFlatIP(dimension)
        self.documents: list[dict[str, Any]] = []

    def add_documents(
        self,
        documents: list[dict[str, Any]],
        embeddings: np.ndarray,
    ) -> None:
        """Add document chunks and their embeddings to FAISS."""

        if not isinstance(embeddings, np.ndarray):
            raise TypeError("Embeddings must be a NumPy array.")

        if embeddings.ndim != 2:
            raise ValueError("Embeddings must be a 2D array.")

        if embeddings.shape[1] != self.dimension:
            raise ValueError(
                f"Expected dimension {self.dimension}, "
                f"received {embeddings.shape[1]}."
            )

        if len(documents) != embeddings.shape[0]:
            raise ValueError(
                "Number of documents must match number of embeddings."
            )

        if not documents:
            return

        if not np.isfinite(embeddings).all():
            raise ValueError("Embeddings contain invalid numeric values.")

        vectors = np.ascontiguousarray(
            embeddings,
            dtype=np.float32,
        )

        self.index.add(vectors)
        self.documents.extend(documents)

    def search(
        self,
        query_embedding: np.ndarray,
        top_k: int = 5,
    ) -> list[dict[str, Any]]:
        """Find the most similar document chunks."""

        if top_k <= 0:
            raise ValueError("top_k must be greater than zero.")

        query = np.asarray(
            query_embedding,
            dtype=np.float32,
        )

        if query.ndim == 1:
            query = query.reshape(1, -1)

        if query.ndim != 2 or query.shape[0] != 1:
            raise ValueError("Query embedding must contain one vector.")

        if query.shape[1] != self.dimension:
            raise ValueError(
                f"Expected query dimension {self.dimension}, "
                f"received {query.shape[1]}."
            )

        if not np.isfinite(query).all():
            raise ValueError("Query contains invalid numeric values.")

        if self.index.ntotal == 0:
            return []

        query = np.ascontiguousarray(query)

        scores, indices = self.index.search(
            query,
            min(top_k, self.index.ntotal),
        )

        results = []

        for score, index in zip(scores[0], indices[0]):

            if index < 0:
                continue

            document = self.documents[int(index)]

            results.append({
                "text": document["text"],
                "metadata": document.get("metadata", {}),
                "score": float(score),
                "_row_id": int(index),
            })

        return results


    @staticmethod
    def _lexical_tokens(text: str) -> list[str]:
        """Tokenize text for the lightweight BM25 retriever."""
        tokens = re.findall(r"[a-z0-9]+", str(text).lower())
        stop_words = {
            "a", "an", "and", "are", "as", "at", "be", "been", "by",
            "did", "do", "does", "for", "from", "how", "in", "is",
            "it", "of", "on", "or", "the", "their", "this", "to",
            "was", "were", "what", "when", "where", "which", "who",
            "why", "with", "would", "during", "often",
        }
        normalized = []
        for token in tokens:
            if token in stop_words:
                continue
            # Small, conservative normalization for common English plurals.
            if len(token) > 4 and token.endswith("ies"):
                token = token[:-3] + "y"
            elif len(token) > 4 and token.endswith("s") and not token.endswith("ss"):
                token = token[:-1]
            normalized.append(token)
        return normalized

    def _bm25_scores(self, query: str) -> list[float]:
        """Return BM25 scores for all stored chunks without external dependencies."""
        tokenized = [self._lexical_tokens(doc.get("text", "")) for doc in self.documents]
        if not tokenized:
            return []
        query_terms = self._lexical_tokens(query)
        if not query_terms:
            return [0.0] * len(tokenized)

        document_frequency: Counter[str] = Counter()
        for terms in tokenized:
            document_frequency.update(set(terms))
        count = len(tokenized)
        average_length = sum(map(len, tokenized)) / max(1, count)
        k1, b = 1.5, 0.75
        scores = []
        for terms in tokenized:
            frequencies = Counter(terms)
            length = len(terms)
            score = 0.0
            for term in query_terms:
                frequency = frequencies.get(term, 0)
                if not frequency:
                    continue
                df = document_frequency.get(term, 0)
                idf = math.log(1.0 + (count - df + 0.5) / (df + 0.5))
                denominator = frequency + k1 * (1.0 - b + b * length / max(1.0, average_length))
                score += idf * frequency * (k1 + 1.0) / denominator
            scores.append(score)
        return scores

    def hybrid_search(
        self,
        query: str,
        query_embedding: np.ndarray,
        top_k: int = 5,
        candidate_k: int | None = None,
        semantic_weight: float = 1.0,
        lexical_weight: float = 1.0,
        rrf_constant: int = 60,
    ) -> list[dict[str, Any]]:
        """Fuse semantic FAISS and BM25 rankings with reciprocal-rank fusion.

        Candidate generation uses the full small corpus by default, avoiding a
        second cutoff hiding a relevant chunk before fusion.
        """
        if not isinstance(query, str) or not query.strip():
            raise ValueError("Query cannot be empty.")
        if top_k <= 0:
            raise ValueError("top_k must be greater than zero.")
        if semantic_weight < 0 or lexical_weight < 0 or semantic_weight + lexical_weight == 0:
            raise ValueError("At least one retrieval weight must be positive.")
        if rrf_constant < 1:
            raise ValueError("rrf_constant must be at least 1.")
        if self.total_documents == 0:
            return []

        if candidate_k is not None and candidate_k <= 0:
            raise ValueError("candidate_k must be greater than zero when provided.")
        candidate_count = min(candidate_k if candidate_k is not None else self.total_documents, self.total_documents)
        semantic = self.search(query_embedding, top_k=candidate_count)
        # FAISS row IDs preserve identity even when chunks have identical text/metadata.
        semantic_order = [int(doc["_row_id"]) for doc in semantic]

        lexical_scores = self._bm25_scores(query)
        lexical_order = sorted(range(len(lexical_scores)), key=lambda i: (-lexical_scores[i], i))
        lexical_order = [i for i in lexical_order if lexical_scores[i] > 0][:candidate_count]

        fused: dict[int, float] = {}
        semantic_rank_by_index = {idx: rank for rank, idx in enumerate(semantic_order, 1)}
        lexical_rank_by_index = {idx: rank for rank, idx in enumerate(lexical_order, 1)}
        for idx, rank in semantic_rank_by_index.items():
            fused[idx] = fused.get(idx, 0.0) + semantic_weight / (rrf_constant + rank)
        for idx, rank in lexical_rank_by_index.items():
            fused[idx] = fused.get(idx, 0.0) + lexical_weight / (rrf_constant + rank)

        # Keep semantic-only candidates as well; lexical zero-match documents are
        # not promoted merely because they happen to exist in the corpus.
        ranked_indices = sorted(fused, key=lambda i: (-fused[i], i))[:top_k]
        semantic_score_by_index = {idx: float(doc.get("score", 0.0)) for idx, doc in zip(semantic_order, semantic)}
        results = []
        for idx in ranked_indices:
            document = self.documents[idx]
            results.append({
                "text": document["text"],
                "metadata": document.get("metadata", {}),
                "score": float(fused[idx]),
                "retrieval_score": float(fused[idx]),
                "semantic_score": semantic_score_by_index.get(idx),
                "bm25_score": float(lexical_scores[idx]),
                "semantic_rank": semantic_rank_by_index.get(idx),
                "lexical_rank": lexical_rank_by_index.get(idx),
                "retrieval_method": "hybrid_rrf",
            })
        return results

    def save(self, directory: str | Path) -> None:
        """Save the FAISS index and document metadata."""

        path = Path(directory)
        path.mkdir(parents=True, exist_ok=True)

        faiss.write_index(
            self.index,
            str(path / "faiss.index"),
        )

        np.save(
            path / "documents.npy",
            np.array(self.documents, dtype=object),
            allow_pickle=True,
        )

    @classmethod
    def load(
        cls,
        directory: str | Path,
        dimension: int = 384,
    ) -> "VectorStore":
        """Load a previously saved vector store."""

        path = Path(directory)

        index_path = path / "faiss.index"
        documents_path = path / "documents.npy"

        if not index_path.is_file():
            raise FileNotFoundError(index_path)

        if not documents_path.is_file():
            raise FileNotFoundError(documents_path)

        store = cls(dimension=dimension)

        loaded_index = faiss.read_index(str(index_path))

        if loaded_index.d != dimension:
            raise ValueError(
                f"Index dimension mismatch: "
                f"expected {dimension}, received {loaded_index.d}."
            )

        if loaded_index.ntotal != len(
            np.load(documents_path, allow_pickle=True)
        ):
            raise ValueError(
                "Index and document metadata counts do not match."
            )

        store.index = loaded_index

        store.documents = np.load(
            documents_path,
            allow_pickle=True,
        ).tolist()

        return store

    @property
    def total_documents(self) -> int:
        """Return the number of indexed document chunks."""

        return self.index.ntotal
