
from typing import Any

from langchain_text_splitters import RecursiveCharacterTextSplitter


def chunk_documents(
    documents: list[dict[str, Any]],
    chunk_size: int = 800,
    chunk_overlap: int = 150,
) -> list[dict[str, Any]]:
    """
    Split extracted document pages into smaller text chunks.

    Each chunk preserves the original document metadata.
    """

    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than zero.")

    if chunk_overlap < 0:
        raise ValueError("chunk_overlap cannot be negative.")

    if chunk_overlap >= chunk_size:
        raise ValueError(
            "chunk_overlap must be smaller than chunk_size."
        )

    if not documents:
        return []

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        length_function=len,
        separators=["\n\n", "\n", ". ", " ", ""],
    )

    chunks = []

    for document in documents:

        text = document.get("text", "").strip()
        metadata = document.get("metadata", {})

        if not text:
            continue

        text_chunks = splitter.split_text(text)

        for index, chunk_text in enumerate(text_chunks):

            if not chunk_text.strip():
                continue

            chunks.append({
                "text": chunk_text,
                "metadata": {
                    **metadata,
                    "chunk_id": len(chunks),
                    "chunk_index": index,
                    "chunk_count": len(text_chunks),
                }
            })

    return chunks
