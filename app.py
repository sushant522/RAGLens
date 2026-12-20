import os
import hashlib
import html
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


# -----------------------------------------------------------------------------
# Configuration
# -----------------------------------------------------------------------------
load_dotenv()
ROOT_DIR = Path(__file__).resolve().parent
# The default application corpus is the bundled 24-paper research collection.
# Set RAG_DOCUMENTS_DIR / RAG_INDEX_DIR in .env to use a separate collection.
DOCUMENTS_DIR = Path(os.getenv("RAG_DOCUMENTS_DIR", str(ROOT_DIR / "data" / "research_corpus")))
INDEX_DIR = Path(os.getenv("RAG_INDEX_DIR", str(ROOT_DIR / "data" / "research_vector_index")))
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

st.set_page_config(
    page_title="RAGLens | Evidence Workspace",
    page_icon="🔎",
    layout="wide",
    initial_sidebar_state="expanded",
)


# -----------------------------------------------------------------------------
# Visual design
# -----------------------------------------------------------------------------
def add_styles() -> None:
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@600;700;800&display=swap');

        :root {
            --ink: #17243b;
            --muted: #748198;
            --line: #e5eaf2;
            --blue: #315efb;
        }

        html, body, [class*="css"] {
            font-family: 'DM Sans', sans-serif;
        }

        .stApp {
            background:
                radial-gradient(circle at 90% 0%, rgba(49, 94, 251, 0.07), transparent 25rem),
                #f5f7fb;
            color: var(--ink);
        }

        .block-container {
            max-width: 1380px;
            padding-top: 1.8rem;
            padding-bottom: 3rem;
        }

        [data-testid="stHeader"] {
            background: rgba(245, 247, 251, 0.85);
        }

        [data-testid="stSidebar"] {
            background: #eef2f9;
            border-right: 1px solid #e1e7f0;
        }

        [data-testid="stSidebar"] .block-container {
            padding-top: 1.4rem;
        }

        [data-testid="stSidebar"] h1,
        [data-testid="stSidebar"] h2,
        [data-testid="stSidebar"] h3,
        [data-testid="stSidebar"] h4,
        [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] h1,
        [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] h2,
        [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] h3,
        [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] h4 {
            color: #172033 !important;
            opacity: 1 !important;
            -webkit-text-fill-color: #172033 !important;
        }

        [data-testid="stSidebar"] label,
        [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p,
        [data-testid="stSidebar"] [data-testid="stCaptionContainer"] p {
            color: #43516a !important;
            opacity: 1 !important;
        }

        h1, h2, h3 {
            font-family: 'Manrope', sans-serif;
            color: var(--ink);
            letter-spacing: -0.035em;
        }

        p, li {
            color: #43516a;
        }

        .hero {
            position: relative;
            overflow: hidden;
            padding: 2rem 2.2rem;
            margin-bottom: 1.2rem;
            border-radius: 24px;
            color: #ffffff;
            background: linear-gradient(118deg, #101d3b 0%, #1c3970 58%, #166d79 120%);
            box-shadow: 0 18px 45px rgba(28, 52, 99, 0.16);
        }

        .hero:after {
            content: "";
            position: absolute;
            width: 250px;
            height: 250px;
            right: -65px;
            top: -125px;
            border: 1px solid rgba(255, 255, 255, 0.17);
            border-radius: 50%;
            box-shadow: 0 0 0 35px rgba(255,255,255,0.035), 0 0 0 72px rgba(255,255,255,0.025);
        }

        .hero-kicker {
            color: #a9c5ff;
            font-size: 0.72rem;
            font-weight: 800;
            letter-spacing: 0.16em;
            text-transform: uppercase;
        }

        .hero-title {
            color: #ffffff;
            font-family: 'Manrope', sans-serif;
            font-size: clamp(2rem, 4vw, 3.05rem);
            font-weight: 800;
            line-height: 1.12;
            letter-spacing: -0.055em;
            margin-top: 0.45rem;
        }

        .hero-title span { color: #7ce1d5; }

        .hero-copy {
            color: #d5e0f4;
            font-size: 0.98rem;
            line-height: 1.6;
            max-width: 760px;
            margin-top: 0.7rem;
        }

        .tag-row {
            display: flex;
            flex-wrap: wrap;
            gap: 0.5rem;
            margin-top: 1.1rem;
        }

        .tag {
            color: #e8f0ff;
            border: 1px solid rgba(255,255,255,0.2);
            border-radius: 999px;
            padding: 0.32rem 0.68rem;
            background: rgba(255,255,255,0.08);
            font-size: 0.74rem;
            font-weight: 700;
        }

        .stat-card {
            height: 100%;
            background: #ffffff;
            border: 1px solid var(--line);
            border-radius: 16px;
            padding: 0.95rem 1.05rem;
            box-shadow: 0 5px 18px rgba(26,44,79,0.035);
        }

        .stat-label {
            color: #718096;
            font-size: 0.72rem;
            font-weight: 800;
            text-transform: uppercase;
            letter-spacing: 0.08em;
        }

        .stat-value {
            color: #172033;
            font-family: 'Manrope', sans-serif;
            font-size: 1.55rem;
            font-weight: 800;
            margin-top: 0.18rem;
            letter-spacing: -0.04em;
        }

        .stat-note {
            color: #8290a5;
            font-size: 0.75rem;
            margin-top: 0.1rem;
        }

        .eyebrow {
            color: #315efb;
            font-size: 0.68rem;
            letter-spacing: 0.13em;
            text-transform: uppercase;
            font-weight: 800;
            margin-bottom: 0.25rem;
        }

        .section-title {
            color: #172033;
            font-family: 'Manrope', sans-serif;
            font-size: 1.38rem;
            font-weight: 800;
            letter-spacing: -0.04em;
        }

        .section-copy {
            color: #758198;
            font-size: 0.88rem;
            line-height: 1.55;
            margin: 0.25rem 0 0.85rem;
        }

        .soft-card {
            height: 100%;
            background: #ffffff;
            border: 1px solid var(--line);
            border-radius: 17px;
            padding: 1.1rem;
            box-shadow: 0 5px 18px rgba(26,44,79,0.035);
        }

        .step-no {
            display: inline-flex;
            width: 2rem;
            height: 2rem;
            border-radius: 10px;
            align-items: center;
            justify-content: center;
            color: #315efb;
            background: #edf2ff;
            font-weight: 800;
            margin-bottom: 0.55rem;
        }

        .step-title {
            color: #1e2a40;
            font-size: 0.96rem;
            font-weight: 800;
            margin-bottom: 0.2rem;
        }

        .step-copy {
            color: #748198;
            font-size: 0.82rem;
            line-height: 1.5;
        }

        .status-pill {
            display: inline-block;
            border-radius: 999px;
            padding: 0.28rem 0.65rem;
            color: #087c70;
            background: #e4f8f4;
            font-size: 0.72rem;
            font-weight: 800;
        }

        .abstention-message {
            background: transparent !important;
            background-color: transparent !important;
            color: #172033 !important;
            -webkit-text-fill-color: #172033 !important;
            border: none !important;
            box-shadow: none !important;
            border-radius: 0 !important;
            padding: 0.35rem 0 !important;
            margin: 0.25rem 0 0.75rem !important;
            font-size: 1rem;
            line-height: 1.6;
            font-weight: 600;
        }

        .answer-label {
            color: #34435d !important;
            -webkit-text-fill-color: #34435d !important;
            opacity: 1 !important;
            text-transform: uppercase;
            letter-spacing: 0.1em;
            font-size: 0.72rem;
            font-weight: 800;
            margin-bottom: 0.55rem;
        }

        /* Improve contrast for generated abstention messages and other alerts. */
        [data-testid="stAlert"],
        [data-testid="stAlert"] > div,
        [data-testid="stAlert"] p,
        [data-testid="stAlert"] span {
            color: #172033 !important;
            -webkit-text-fill-color: #172033 !important;
            opacity: 1 !important;
        }

        [data-testid="stAlert"] {
            background: #fff4e5 !important;
            border: 1px solid #f0c987 !important;
            border-radius: 12px !important;
        }

        [data-testid="stAlert"] svg {
            color: #9a5b00 !important;
            fill: #9a5b00 !important;
        }

        div[data-testid="stForm"] {
            background: #ffffff;
            border: 1px solid var(--line);
            border-radius: 15px;
            padding: 1rem;
        }

        div[data-testid="stFileUploader"] {
            background: #f9fbff;
            border: 1px dashed #b7c5dc;
            border-radius: 15px;
            padding: 0.65rem;
        }

        div[data-testid="stExpander"] {
            border: 1px solid var(--line);
            border-radius: 13px;
            background: #ffffff;
        }

        .stTextArea textarea {
            border-radius: 12px;
            border-color: #dce4f0;
            background: #fbfcff;
            color: #172033 !important;
            -webkit-text-fill-color: #172033 !important;
        }

        .stButton > button,
        [data-testid="stFormSubmitButton"] button {
            border-radius: 11px;
            min-height: 2.7rem;
            font-weight: 800;
            transition: all 0.18s ease;
        }

        .stButton > button[kind="primary"],
        [data-testid="stFormSubmitButton"] button[kind="primary"] {
            border: 0;
            background: linear-gradient(110deg, #315efb, #287dcf);
            color: #ffffff;
            box-shadow: 0 7px 16px rgba(49,94,251,0.18);
        }

        .stButton > button:hover,
        [data-testid="stFormSubmitButton"] button:hover {
            transform: translateY(-1px);
        }

        .stTabs [data-baseweb="tab-list"] {
            gap: 0.4rem;
            background: #eaf0f8;
            padding: 0.35rem;
            border-radius: 13px;
        }

        .stTabs [data-baseweb="tab"] {
            height: 2.65rem;
            border-radius: 10px;
            color: #64728a;
            font-weight: 800;
        }

        .stTabs [aria-selected="true"] {
            background: #ffffff;
            color: #244ecb;
            box-shadow: 0 2px 8px rgba(30,50,90,0.08);
        }

        [data-testid="stMetric"] {
            background: #ffffff;
            border: 1px solid var(--line);
            border-radius: 13px;
            padding: 0.75rem 0.85rem;
        }

        .footer-note {
            color: #8a96a9;
            font-size: 0.76rem;
            text-align: center;
            padding: 1.1rem 0 0.2rem;
        }

        @media (max-width: 700px) {
            .block-container { padding-top: 1rem; }
            .hero { padding: 1.45rem; border-radius: 18px; }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


# -----------------------------------------------------------------------------
# Helpers and RAG services (same ingestion/retrieval/generation pipeline)
# -----------------------------------------------------------------------------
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
    return re.sub(r"^[0-9a-fA-F]{12}_", "", Path(str(source)).name)


def friendly_error(error: Exception) -> str:
    message = str(error)
    lowered = message.lower()
    if "429" in lowered or "rate-limit" in lowered or "rate limit" in lowered:
        return "Groq quota/rate limit reached. Check your Groq usage and retry later."
    if "503" in lowered or "temporarily busy" in lowered or "overloaded" in lowered:
        return "Groq is temporarily unavailable. Your local index is safe; retry later."
    if "timeout" in lowered or "timed out" in lowered:
        return "The Groq request timed out. Your local index is safe; retry later."
    return message


@st.cache_resource(show_spinner="Loading local embedding model and document index...")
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


def render_stat(label: str, value: str, note: str) -> None:
    st.markdown(
        f'<div class="stat-card"><div class="stat-label">{html.escape(label)}</div>'
        f'<div class="stat-value">{html.escape(value)}</div>'
        f'<div class="stat-note">{html.escape(note)}</div></div>',
        unsafe_allow_html=True,
    )


def render_section_heading(kicker: str, title: str, copy: str) -> None:
    st.markdown(
        f'<div class="eyebrow">{html.escape(kicker)}</div>'
        f'<div class="section-title">{html.escape(title)}</div>'
        f'<div class="section-copy">{html.escape(copy)}</div>',
        unsafe_allow_html=True,
    )


# -----------------------------------------------------------------------------
# App startup
# -----------------------------------------------------------------------------
add_styles()

try:
    with st.spinner("Preparing RAGLens and loading local models..."):
        pipeline = initialize_pipeline()
        answer_generator = initialize_generator()
except Exception as error:
    st.error("RAGLens could not initialize.")
    st.code(friendly_error(error))
    st.stop()

assistant = RAGAssistant(
    pipeline.vector_store,
    pipeline,
    answer_generator,
    DEFAULT_TOP_K,
    DEFAULT_RETRIEVAL_MODE,
)

stored_pdfs = sorted(DOCUMENTS_DIR.glob("*.pdf"), key=lambda path: path.name.lower())
stored_pdf_count = len(stored_pdfs)
indexed_chunk_count = pipeline.vector_store.total_documents


# -----------------------------------------------------------------------------
# Sidebar
# -----------------------------------------------------------------------------
with st.sidebar:
    st.markdown(
        '<div style="font-family:Manrope,sans-serif;font-size:1.45rem;font-weight:800;color:#172033;">🔎 RAGLens</div>'
        '<div style="font-size:.73rem;color:#748198;font-weight:700;letter-spacing:.12em;">DOCUMENT INTELLIGENCE</div>',
        unsafe_allow_html=True,
    )
    st.markdown("---")
    st.markdown("### Retrieval settings")
    assistant.top_k = st.slider("Evidence chunks to retrieve", 1, 5, DEFAULT_TOP_K)
    assistant.retrieval_mode = st.selectbox(
        "Retrieval strategy",
        ["hybrid", "semantic"],
        index=0 if DEFAULT_RETRIEVAL_MODE == "hybrid" else 1,
        format_func=lambda value: "Hybrid · FAISS + BM25" if value == "hybrid" else "Semantic · FAISS",
        help="Hybrid combines semantic similarity with BM25 keyword ranking using reciprocal-rank fusion.",
    )
    st.divider()
    st.markdown("### Active model")
    st.caption(f"**Embeddings**  \n{EMBEDDING_MODEL}")
    st.caption(f"**Generation**  \n{answer_generator.provider} · {answer_generator.model_name}")
    st.caption("**Vector index**  \nFAISS")
    st.divider()
    st.markdown("### Workspace status")
    st.metric("PDF documents", stored_pdf_count)
    st.metric("Indexed chunks", indexed_chunk_count)
    st.caption("Files and the vector index are stored locally in this project.")


# -----------------------------------------------------------------------------
# Main header and dashboard metrics
# -----------------------------------------------------------------------------
st.markdown(
    """
    <div class="hero">
        <div class="hero-kicker">Evidence-first document intelligence</div>
        <div class="hero-title">Turn your PDFs into <span>verifiable answers.</span></div>
        <div class="hero-copy">Search across documents, inspect the evidence behind every response, and know when the answer is not in your files.</div>
        <div class="tag-row">
            <span class="tag">Hybrid retrieval</span>
            <span class="tag">Page-level citations</span>
            <span class="tag">Explicit abstention</span>
            <span class="tag">Local embeddings</span>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

metric_columns = st.columns(4)
with metric_columns[0]:
    render_stat("PDF library", str(stored_pdf_count), "Documents available")
with metric_columns[1]:
    render_stat("Knowledge index", f"{indexed_chunk_count:,}", "Indexed text chunks")
with metric_columns[2]:
    render_stat("Retrieval mode", assistant.retrieval_mode.title(), "Current search strategy")
with metric_columns[3]:
    render_stat("Answer provider", answer_generator.provider.upper(), "Configured generation API")

ask_tab, library_tab, guide_tab = st.tabs(
    ["✦  Ask your documents", "▤  Document library", "ⓘ  How it works"]
)

if "last_answer_result" not in st.session_state:
    st.session_state.last_answer_result = None
if "last_question" not in st.session_state:
    st.session_state.last_question = ""


# -----------------------------------------------------------------------------
# Ask your documents
# -----------------------------------------------------------------------------
with ask_tab:
    st.markdown("")
    left_column, right_column = st.columns([1.55, 0.85], gap="large")

    with left_column:
        render_section_heading(
            "Ask RAGLens",
            "What would you like to find?",
            "Ask in natural language. RAGLens searches your indexed PDFs and builds an answer from the retrieved evidence.",
        )

        if indexed_chunk_count == 0:
            st.info("Your document library is empty. Open the **Document library** tab to upload and index a PDF first.")
        else:
            with st.form("question_form", clear_on_submit=False):
                question_input = st.text_area(
                    "Your question",
                    placeholder="Example: How much electricity does the solar programme generate?",
                    height=110,
                    key="question_input",
                    label_visibility="collapsed",
                )
                submitted = st.form_submit_button(
                    "Find evidence and generate answer  →",
                    type="primary",
                    use_container_width=True,
                )

            st.caption("Tip: Ask a specific question. Answers are grounded in your indexed documents.")

            if submitted:
                if not question_input.strip():
                    st.warning("Please enter a question before submitting.")
                else:
                    st.session_state.last_question = question_input.strip()
                    st.session_state.last_answer_result = None
                    streamed_answer = ""
                    stream_placeholder = st.empty()
                    try:
                        with st.spinner("Searching your documents and generating an answer..."):
                            for event in assistant.stream(st.session_state.last_question):
                                if event["type"] == "retrieval_complete":
                                    stream_placeholder.caption("Evidence found. Preparing your answer...")
                                elif event["type"] == "token":
                                    streamed_answer += event["text"]
                                    stream_placeholder.markdown(streamed_answer + " ▌")
                                elif event["type"] == "complete":
                                    st.session_state.last_answer_result = event["result"]
                        stream_placeholder.empty()
                        if st.session_state.last_answer_result is None:
                            raise RuntimeError("The answer stream ended unexpectedly.")
                    except Exception as error:
                        stream_placeholder.empty()
                        st.error(friendly_error(error))

            result = st.session_state.last_answer_result
            if result:
                st.markdown("---")
                st.markdown(
                    '<div class="answer-label">Answer generated from your documents</div>',
                    unsafe_allow_html=True,
                )
                if result.get("abstained"):
                    abstention_text = html.escape(
                        result.get("answer", "The documents do not provide enough information to answer this question.")
                    )
                    st.markdown(
                        f'<div class="abstention-message">{abstention_text}</div>',
                        unsafe_allow_html=True,
                    )
                else:
                    with st.container(border=True):
                        st.markdown(result.get("answer", "No answer was returned."))

                st.caption(
                    f"Model: {result.get('model', answer_generator.model_name)} · "
                    f"Question: {st.session_state.last_question}"
                )

                timings = result.get("timings", {})
                timing_columns = st.columns(4)
                timing_columns[0].metric("Embedding", f"{timings.get('embedding_seconds', 0):.3f}s")
                timing_columns[1].metric("Retrieval", f"{timings.get('retrieval_seconds', 0):.3f}s")
                timing_columns[2].metric("Generation", f"{timings.get('generation_seconds', 0):.2f}s")
                timing_columns[3].metric("Total time", f"{timings.get('total_seconds', 0):.2f}s")

                sources = result.get("sources", [])
                retrieved_documents = result.get("retrieved_documents", [])
                st.markdown("#### Supporting sources")
                if sources:
                    for source in sources:
                        source_name = display_filename(source.get("source", "Unknown source"))
                        label = f"{source.get('citation_id', '[?]')}  {source_name}  ·  Page {source.get('page', 'Unknown')}"
                        with st.expander(label):
                            st.markdown("**Evidence passage**")
                            st.write(source.get("text", "No passage text available."))
                else:
                    st.caption("No supporting source passages were returned.")

                with st.expander(f"Inspect retrieved evidence ({len(retrieved_documents)} chunks)"):
                    if retrieved_documents:
                        for index, document in enumerate(retrieved_documents, start=1):
                            metadata = document.get("metadata", {})
                            source_name = display_filename(metadata.get("source", "Unknown source"))
                            score = float(document.get("score", 0.0))
                            st.markdown(
                                f"**{index}. {source_name} · Page {metadata.get('page', 'Unknown')} · Score {score:.4f}**"
                            )
                            st.write(document.get("text", ""))
                            if index < len(retrieved_documents):
                                st.divider()
                    else:
                        st.caption("No retrieved chunks are available.")

    with right_column:
        with st.container(border=True):
            render_section_heading(
                "Your workflow",
                "From PDF to evidence",
                "A transparent retrieval pipeline, not a black box.",
            )
            steps = [
                ("01", "Read documents", "Extract text page by page and preserve source metadata."),
                ("02", "Build the index", "Create overlapping chunks, local embeddings, and a keyword index."),
                ("03", "Retrieve evidence", "Combine FAISS and BM25 rankings with Reciprocal Rank Fusion."),
                ("04", "Answer responsibly", "Generate a cited response or abstain when evidence is insufficient."),
            ]
            for number, title, copy in steps:
                st.markdown(
                    f'<div style="display:flex;gap:.8rem;margin:.85rem 0 1rem;">'
                    f'<div style="flex:0 0 2.1rem;height:2.1rem;border-radius:10px;background:#edf2ff;color:#315efb;display:flex;align-items:center;justify-content:center;font-weight:800;font-size:.78rem;">{number}</div>'
                    f'<div><div style="font-weight:800;color:#1e2a40;margin-bottom:.16rem;">{title}</div>'
                    f'<div style="font-size:.81rem;color:#78859a;line-height:1.48;">{copy}</div></div></div>',
                    unsafe_allow_html=True,
                )

        with st.container(border=True):
            st.markdown("**Designed for verifiability**")
            st.markdown(
                "- Source document and page references\n"
                "- Supporting evidence passages\n"
                "- Retrieval and generation timings\n"
                "- Abstention when evidence is missing"
            )
            st.caption("Inspect the retrieved passages to verify how the answer was produced.")


# -----------------------------------------------------------------------------
# Document library and ingestion
# -----------------------------------------------------------------------------
with library_tab:
    st.markdown("")
    render_section_heading(
        "Manage knowledge",
        "Your document library",
        "Add PDFs to your workspace. RAGLens extracts, chunks, embeds, and indexes them for question answering.",
    )

    upload_column, info_column = st.columns([1.35, 0.65], gap="large")
    with upload_column:
        with st.container(border=True):
            st.markdown("#### Add PDF documents")
            uploaded_files = st.file_uploader(
                "Drag and drop PDF files here, or browse your computer",
                type=["pdf"],
                accept_multiple_files=True,
                help="You can upload multiple PDF documents at once.",
            )

            if uploaded_files:
                st.caption(f"{len(uploaded_files)} file(s) selected")
                for uploaded_file in uploaded_files:
                    st.markdown(f"📄  {html.escape(uploaded_file.name)}")

                if st.button("Process and index selected PDFs  →", type="primary", use_container_width=True):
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
                                st.info("All selected documents are already in your library.")
                            else:
                                with st.spinner("Extracting text, creating embeddings, and updating the index..."):
                                    result = pipeline.ingest(temp_path)

                                if result["page_count"] == 0:
                                    st.error("No readable PDF pages were found.")
                                else:
                                    for item in new_files:
                                        if item["temp_path"].exists():
                                            shutil.copy2(item["temp_path"], DOCUMENTS_DIR / item["stored_name"])
                                    pipeline.save(INDEX_DIR)
                                    st.success("Your documents have been indexed successfully.")
                                    result_columns = st.columns(3)
                                    result_columns[0].metric("PDFs processed", result["processed_files"])
                                    result_columns[1].metric("New chunks", result["chunk_count"])
                                    result_columns[2].metric("Total chunks", result["indexed_count"])
                                    if duplicate_count:
                                        st.info(f"Skipped {duplicate_count} duplicate PDF(s).")
                                    for item_error in result["errors"]:
                                        st.warning(str(item_error))
                                    st.rerun()
                    except Exception as error:
                        st.error("Document ingestion failed.")
                        st.code(friendly_error(error))
            else:
                st.caption("PDF only · Multiple files supported · Duplicate files are skipped automatically")

    with info_column:
        with st.container(border=True):
            st.markdown("#### Indexing pipeline")
            st.markdown(
                "**1. Extract**  \nRead text from every PDF page.\n\n"
                "**2. Split**  \nCreate overlapping text chunks.\n\n"
                "**3. Embed**  \nGenerate local sentence embeddings.\n\n"
                "**4. Index**  \nSave searchable vectors and metadata."
            )
        with st.container(border=True):
            st.markdown("#### Workspace summary")
            st.metric("Stored documents", stored_pdf_count)
            st.metric("Indexed chunks", indexed_chunk_count)

    st.markdown("### Indexed documents")
    if stored_pdfs:
        for pdf_path in stored_pdfs:
            try:
                size_kb = pdf_path.stat().st_size / 1024
            except OSError:
                size_kb = 0
            clean_name = html.escape(display_filename(pdf_path.name))
            st.markdown(
                '<div style="display:flex;align-items:center;gap:.8rem;background:#fff;border:1px solid #e5eaf2;border-radius:13px;padding:.85rem 1rem;margin:.45rem 0;">'
                '<div style="width:2.5rem;height:2.5rem;display:flex;align-items:center;justify-content:center;border-radius:10px;background:#fff0f0;font-size:.8rem;font-weight:800;color:#be4452;">PDF</div>'
                f'<div style="flex:1;min-width:0;"><div style="font-weight:800;color:#253149;overflow-wrap:anywhere;">{clean_name}</div>'
                f'<div style="color:#8793a7;font-size:.76rem;">{size_kb:.1f} KB · Available in local index</div></div>'
                '<span class="status-pill">Indexed</span></div>',
                unsafe_allow_html=True,
            )
    else:
        st.info("No PDFs have been indexed yet. Upload your first document above.")


# -----------------------------------------------------------------------------
# About / process guide
# -----------------------------------------------------------------------------
with guide_tab:
    st.markdown("")
    render_section_heading(
        "About RAGLens",
        "Evidence before answers",
        "A document question-answering workflow designed to be inspected and verified.",
    )

    guide_columns = st.columns(4, gap="medium")
    guide_items = [
        ("01", "Ingest", "Extract PDF text page by page and preserve document metadata."),
        ("02", "Understand", "Create overlapping chunks and local sentence embeddings."),
        ("03", "Retrieve", "Fuse FAISS and BM25 results to select supporting evidence."),
        ("04", "Respond", "Generate a grounded answer or abstain when evidence is missing."),
    ]
    for column, item in zip(guide_columns, guide_items):
        number, title, copy = item
        with column:
            st.markdown(
                f'<div class="soft-card"><div class="step-no">{number}</div>'
                f'<div class="step-title">{title}</div><div class="step-copy">{copy}</div></div>',
                unsafe_allow_html=True,
            )

    st.markdown("")
    details_left, details_right = st.columns(2, gap="large")
    with details_left:
        with st.container(border=True):
            st.markdown("#### Technology")
            st.markdown(
                "- **PDF processing:** PyMuPDF\n"
                "- **Chunking:** LangChain text splitters\n"
                "- **Embeddings:** Sentence Transformers\n"
                "- **Vector search:** FAISS\n"
                "- **Keyword search:** BM25\n"
                "- **Ranking fusion:** Reciprocal Rank Fusion\n"
                "- **Generation:** Configured LLM provider\n"
                "- **Interface:** Streamlit"
            )

    with details_right:
        with st.container(border=True):
            st.markdown("#### Current scope and limitations")
            st.markdown(
                "- The bundled research corpus contains 24 open-access papers.\n"
                "- The benchmark contains 34 questions: 24 answerable and 10 unanswerable.\n"
                "- Retrieval metrics use labelled source/page chunks from the benchmark.\n"
                "- Retrieval results do not represent end-to-end answer accuracy.\n"
                "- Answer-quality and faithfulness values are lexical proxies, not human semantic judgments."
            )
            st.caption("See README.md for benchmark methodology, results and limitations.")


st.markdown(
    '<div class="footer-note">RAGLens · Evidence-first document intelligence · Cited answers · Explicit abstention</div>',
    unsafe_allow_html=True,
)
