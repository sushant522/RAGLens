
from pathlib import Path
from typing import Any

from src.ingestion.batch_loader import ingest_directory
from src.preprocessing.chunker import chunk_documents
from src.embeddings.embedder import EmbeddingGenerator
from src.retrieval.vector_store import VectorStore


class RAGIngestionPipeline:
    """Complete document ingestion pipeline for RAGLens."""

    def __init__(
        self,
        embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2",
        chunk_size: int = 800,
        chunk_overlap: int = 150,
        batch_size: int = 32,
    ):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

        self.embedder = EmbeddingGenerator(
            model_name=embedding_model,
            batch_size=batch_size,
        )

        self.vector_store = VectorStore(
            dimension=self.embedder.embedding_dimension
        )

    def ingest(self, directory: str | Path) -> dict[str, Any]:
        """
        Process a directory of PDFs and add their chunks to FAISS.

        Returns ingestion statistics and error information.
        """

        ingestion_result = ingest_directory(directory)

        documents = ingestion_result["documents"]

        if not documents:
            return {
                **ingestion_result,
                "chunk_count": 0,
                "embedding_count": 0,
                "indexed_count": self.vector_store.total_documents,
            }

        chunks = chunk_documents(
            documents,
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
        )

        if not chunks:
            return {
                **ingestion_result,
                "chunk_count": 0,
                "embedding_count": 0,
                "indexed_count": self.vector_store.total_documents,
            }

        texts = [
            chunk["text"]
            for chunk in chunks
        ]

        embeddings = self.embedder.generate_embeddings(texts)

        self.vector_store.add_documents(
            chunks,
            embeddings,
        )

        return {
            **ingestion_result,
            "chunk_count": len(chunks),
            "embedding_count": len(embeddings),
            "indexed_count": self.vector_store.total_documents,
        }

    def save(self, directory: str | Path) -> None:
        """Save the vector database."""

        self.vector_store.save(directory)

    def search(
        self,
        query: str,
        top_k: int = 5,
    ) -> list[dict[str, Any]]:
        """Search indexed documents using a natural-language query."""

        query_embedding = self.embedder.generate_query_embedding(query)

        return self.vector_store.search(
            query_embedding,
            top_k=top_k,
        )
