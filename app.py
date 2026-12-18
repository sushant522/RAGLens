import os
import hashlib
import re
import shutil
import tempfile
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv

from src.ingestion.pipeline import RAGIngestionPipeline
from src.retrieval.vector_store import VectorStore
from src.generation.answer_generator import AnswerGenerator
from src.generation.rag_assistant import RAGAssistant


load_dotenv()
ROOT_DIR = Path(__file__).resolve().parent
DOCUMENTS_DIR = ROOT_DIR / "data" / "documents"
INDEX_DIR = ROOT_DIR / "data" / "vector_index"
DOCUMENTS_DIR.mkdir(parents=True, exist_ok=True)
INDEX_DIR.mkdir(parents=True, exist_ok=True)

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
try:
    DEFAULT_TOP_K = max(1, min(5, int(os.getenv("RAG_TOP_K", "5"))))
except ValueError:
    DEFAULT_TOP_K = 5
DEFAULT_RETRIEVAL_MODE = os.getenv("RAG_RETRIEVAL_MODE", "hybrid").strip().lower()
if DEFAULT_RETRIEVAL_MODE not in {"semantic", "hybrid"}:
    DEFAULT_RETRIEVAL_MODE = "hybrid"


st.set_page_config(page_title="RAGLens | Document Intelligence", page_icon="🔎", layout="wide")
st.title("🔎 RAGLens")
st.caption("Evidence-grounded AI research and document question answering")
st.markdown(
    "Upload PDFs, ask questions across documents, and receive concise answers "
    "with traceable evidence and page-level citations."
)


def calculate_file_hash(file_bytes: bytes) -> str:
    return hashlib.sha256(file_bytes).hexdigest()


def get_existing_hashes() -> set[str]:
    hashes = set()
    for pdf_path in DOCUMENTS_DIR.glob("*.pdf"):
        try:
            hashes.add(hashlib.sha256(pdf_path.read_bytes()).hexdigest())
        except OSError:
            continue
    return hashes


def safe_filename(filename: str) -> str:
    filename = Path(filename).name
    filename = re.sub(r"[^a-zA-Z0-9._-]", "_", filename)
    return filename or "document.pdf"


def display_filename(source: str) -> str:
    """Hide the internal SHA-256 prefix while retaining the stored filename."""
    return re.sub(r"^[0-9a-fA-F]{12}_", "", Path(str(source)).name)


def friendly_error(error: Exception) -> str:
    message = str(error)
    lowered = message.lower()
    if "429" in lowered or "rate-limit" in lowered or "rate limit" in lowered:
        return "The selected provider quota/rate limit was reached. Check provider usage and retry later."
    if "503" in lowered or "temporarily busy" in lowered or "overloaded" in lowered:
        return "The selected provider is temporarily overloaded/unavailable. Your local index is safe; retry later or switch provider."
    if "timeout" in lowered or "timed out" in lowered:
        return "The selected provider request timed out. Your local index is safe; retry or switch provider."
    return message


@st.cache_resource(show_spinner="Loading embedding model and FAISS index...")
def initialize_pipeline():
    pipeline = RAGIngestionPipeline(
        embedding_model=EMBEDDING_MODEL,
        chunk_size=800,
        chunk_overlap=150,
        batch_size=32,
    )
    index_file = INDEX_DIR / "faiss.index"
    documents_file = INDEX_DIR / "documents.npy"
    if index_file.exists() and documents_file.exists():
        pipeline.vector_store = VectorStore.load(
            INDEX_DIR,
            dimension=pipeline.embedder.embedding_dimension,
        )
    pipeline.embedder.warm_up()
    return pipeline


@st.cache_resource(show_spinner=False)
def initialize_generator():
    return AnswerGenerator(
        provider=os.getenv("LLM_PROVIDER", "groq"),
        max_output_tokens=512,
        temperature=0.1,
        request_timeout_ms=int(os.getenv("LLM_REQUEST_TIMEOUT_MS", "90000")),
        max_retries=int(os.getenv("LLM_MAX_RETRIES", "2")),
    )


try:
    with st.spinner("Preparing RAGLens and loading local models..."):
        pipeline = initialize_pipeline()
        answer_generator = initialize_generator()
except Exception as error:
    st.error("RAGLens could not initialize.")
    st.code(friendly_error(error))
    st.stop()

assistant = RAGAssistant(pipeline.vector_store, pipeline, answer_generator, DEFAULT_TOP_K, DEFAULT_RETRIEVAL_MODE)

with st.sidebar:
    st.header("⚙️ Settings")
    assistant.top_k = st.slider("Number of retrieved chunks", 1, 5, DEFAULT_TOP_K)
    assistant.retrieval_mode = st.selectbox(
        "Retrieval strategy", ["hybrid", "semantic"],
        index=0 if DEFAULT_RETRIEVAL_MODE == "hybrid" else 1,
        help="Hybrid combines semantic similarity with BM25 keyword ranking using reciprocal-rank fusion.",
    )
    st.divider()
    st.subheader("System information")
    st.caption(f"Embedding: {EMBEDDING_MODEL}")
    st.caption(f"Generation: {answer_generator.provider} / {answer_generator.model_name}")
    st.caption(f"Retrieval: {assistant.retrieval_mode} (FAISS + BM25 when hybrid)")
    st.caption("Vector database: FAISS – cosine similarity")
    st.divider()
    st.subheader("Document statistics")
    st.metric("Stored PDFs", len(list(DOCUMENTS_DIR.glob("*.pdf"))))
    st.metric("Indexed chunks", pipeline.vector_store.total_documents)

st.header("📄 Document Management")
uploaded_files = st.file_uploader("Upload PDF documents", type=["pdf"], accept_multiple_files=True)

if uploaded_files:
    st.write(f"Selected files: **{len(uploaded_files)}**")
    for uploaded_file in uploaded_files:
        st.write(f"📄 {uploaded_file.name}")

    if st.button("Process and Index Documents", type="primary", use_container_width=True):
        existing_hashes = get_existing_hashes()
        new_files = []
        duplicate_count = 0
        try:
            with tempfile.TemporaryDirectory(dir=str(ROOT_DIR / "data")) as temp_directory:
                temp_path = Path(temp_directory)
                for uploaded_file in uploaded_files:
                    file_bytes = uploaded_file.getvalue()
                    file_hash = calculate_file_hash(file_bytes)
                    if file_hash in existing_hashes:
                        duplicate_count += 1
                        continue
                    existing_hashes.add(file_hash)
                    stored_name = f"{file_hash[:12]}_{safe_filename(uploaded_file.name)}"
                    temp_file = temp_path / stored_name
                    temp_file.write_bytes(file_bytes)
                    new_files.append({"temp_path": temp_file, "stored_name": stored_name})

                if not new_files:
                    st.info("All selected documents are already stored.")
                else:
                    with st.spinner("Extracting, chunking, embedding and indexing PDFs..."):
                        result = pipeline.ingest(temp_path)
                    if result["page_count"] == 0:
                        st.error("No readable PDF pages were found.")
                    else:
                        for item in new_files:
                            if item["temp_path"].exists():
                                shutil.copy2(item["temp_path"], DOCUMENTS_DIR / item["stored_name"])
                        pipeline.save(INDEX_DIR)
                        st.success("Document processing completed.")
                        c1, c2, c3 = st.columns(3)
                        c1.metric("PDFs processed", result["processed_files"])
                        c2.metric("Chunks created", result["chunk_count"])
                        c3.metric("Total indexed chunks", result["indexed_count"])
                        if duplicate_count:
                            st.info(f"Skipped {duplicate_count} duplicate PDF(s).")
                        for item_error in result["errors"]:
                            st.warning(str(item_error))
                        st.rerun()
        except Exception as error:
            st.error("Document ingestion failed.")
            st.code(friendly_error(error))

st.divider()
st.header("💬 Ask Your Documents")

if pipeline.vector_store.total_documents == 0:
    st.info("Upload and index PDFs before asking questions.")
else:
    question = st.text_area(
        "Enter your question",
        placeholder="Example: How much did water use decrease?",
        height=90,
    )
    if st.button("Generate Answer", type="primary", use_container_width=True):
        if not question.strip():
            st.warning("Please enter a question.")
        else:
            st.subheader("🧠 Generated Answer")
            answer_placeholder = st.empty()
            answer_placeholder.markdown("_Retrieving evidence..._")
            final_result = None
            answer_text = ""
            try:
                for event in assistant.stream(question):
                    if event["type"] == "retrieval_complete":
                        answer_placeholder.markdown("_Evidence found. Generating answer..._")
                    elif event["type"] == "token":
                        current = answer_placeholder.markdown  # keep placeholder stable
                        # Streamlit markdown is updated incrementally below.
                        answer_text += event["text"]
                        current(answer_text)
                    elif event["type"] == "complete":
                        final_result = event["result"]

                if final_result is None:
                    raise RuntimeError("The answer stream ended unexpectedly.")

                # Render the final answer exactly once. During streaming the placeholder
                # may already contain partial text; replace it rather than adding a second copy.
                if final_result["abstained"]:
                    answer_placeholder.warning(final_result["answer"])
                else:
                    answer_placeholder.markdown(final_result["answer"])
                st.caption(f"Model: {final_result.get('model', answer_generator.model_name)}")

                timings = final_result.get("timings", {})
                st.subheader("⏱️ Performance breakdown")
                c1, c2, c3, c4 = st.columns(4)
                c1.metric("Embedding", f"{timings.get('embedding_seconds', 0):.3f}s")
                c2.metric("FAISS retrieval", f"{timings.get('retrieval_seconds', 0):.3f}s")
                c3.metric("Generation", f"{timings.get('generation_seconds', 0):.2f}s")
                c4.metric("Total", f"{timings.get('total_seconds', 0):.2f}s")

                st.subheader("📚 Supporting Sources")
                for source in final_result.get("sources", []):
                    source_name = display_filename(source.get("source", "Unknown source"))
                    label = f"{source.get('citation_id', '[?]')} {source_name} | Page {source.get('page', 'Unknown')}"
                    with st.expander(label):
                        st.write("**Evidence:**")
                        st.text(source.get("text", ""))

                st.subheader("🔍 Retrieved Evidence")
                for index, document in enumerate(final_result.get("retrieved_documents", []), start=1):
                    metadata = document.get("metadata", {})
                    source_name = display_filename(metadata.get("source", "Unknown source"))
                    score = float(document.get("score", 0.0))
                    with st.expander(
                        f"Result {index} | {source_name} | Page {metadata.get('page', 'Unknown')} | Score {score:.4f}"
                    ):
                        st.text(document.get("text", ""))
            except Exception as error:
                st.error(friendly_error(error))
            finally:
                answer_text = ""

st.divider()
st.caption("RAGLens | Evidence-Grounded AI Research & RAG Evaluation Platform")
