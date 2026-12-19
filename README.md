# 🔎 RAGLens
### Evidence-Grounded AI Research & RAG Evaluation Platform

RAGLens is a PDF question-answering platform that retrieves evidence from uploaded documents and generates answers with source and page references. When the supplied documents do not contain enough information, it can abstain instead of guessing.

## Features

- Upload and index multiple PDF documents.
- Extract text page by page with PyMuPDF and preserve source metadata.
- Create overlapping chunks and local embeddings with Sentence Transformers (`all-MiniLM-L6-v2`).
- Retrieve evidence using FAISS semantic search and BM25 keyword search.
- Combine rankings with Reciprocal Rank Fusion (RRF).
- Generate evidence-grounded answers using the configured LLM provider (Groq is the demonstrated configuration).
- Display supporting passages, document names, page numbers, and retrieved evidence.
- Abstain when the supplied documents do not support an answer.
- Evaluate retrieval using Hit Rate@K, Precision@K, and Recall@K.

## Architecture

```text
PDFs → Page-level extraction → Chunking + metadata
                                  ├─→ Sentence embeddings → FAISS
                                  └─→ BM25 keyword index
Question → Semantic + keyword retrieval → RRF top-K evidence
         → LLM generation → Cited answer or abstention

Retrieval benchmark → JSON / CSV evaluation summary
```

## Technology

| Area | Technology |
|---|---|
| Language / UI | Python, Streamlit |
| PDF extraction | PyMuPDF |
| Chunking | LangChain text splitters |
| Embeddings | Sentence Transformers (`all-MiniLM-L6-v2`) |
| Vector retrieval | FAISS |
| Keyword retrieval | BM25 |
| Ranking | Reciprocal Rank Fusion (RRF) |
| Answer generation | Groq API (tested); optional provider integrations are included |
| Tests / evaluation | pytest, Python, Pandas |

## Retrieval benchmark results

The 50-question benchmark contains 40 answerable and 10 unanswerable questions. The completed hybrid retrieval-only run used `top_k=5`.

| Metric | Result |
|---|---:|
| Hit Rate@5 | **1.000** |
| Precision@5 | **0.360** |
| Recall@5 | **0.900** |

All 40 answerable questions retrieved at least one labelled relevant chunk in the top five. Precision and recall are chunk-level retrieval metrics; they are not end-to-end answer accuracy or human-graded faithfulness scores. The evaluator's retrieval metric denominators exclude unanswerable questions.

An aggregate-only record of these observed results is included in `reports/retrieval_benchmark_summary.json` and `.csv`. After running the benchmark locally, the evaluator-generated `reports/evaluation_report.json` and `reports/evaluation_results.csv` should also be retained and committed as the detailed run outputs.

## Run locally (Windows PowerShell)

### 1. Clone and enter the repository

```powershell
git clone https://github.com/sushant522/RAGLens.git
cd RAGLens
```

### 2. Create and activate a virtual environment

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

### 3. Install dependencies

```powershell
python -m pip install -r requirements.txt
```

### 4. Configure the model provider

Copy the example configuration and add your own API key:

```powershell
Copy-Item .env.example .env
```

Open `.env` and set `GROQ_API_KEY` to your key. The supplied example configures Groq, the model name, retrieval mode, and top-K setting. Never commit `.env` or expose API keys.

### 5. Start the application

```powershell
python -m streamlit run app.py
```

Open the local Streamlit URL shown in the terminal.

## Tests and evaluation

Run unit tests:

```powershell
python -m pytest -q
```

Run the 50-question hybrid retrieval benchmark without using LLM API calls:

```powershell
python -m evaluate --top-k 5 --retrieval-mode hybrid --skip-generation
```

See [`README_EVALUATION.md`](README_EVALUATION.md) for evaluation methodology, interpretation, and limitations.

## Project structure

```text
RAGLens/
├── app.py
├── src/
│   ├── embeddings/
│   ├── generation/
│   ├── ingestion/
│   ├── preprocessing/
│   └── retrieval/
├── tests/
├── data/
│   ├── documents/       # Three synthetic demo PDFs
│   ├── evaluation/      # Labelled 30- and 50-question benchmarks
│   └── vector_index/    # Demo FAISS index and chunk metadata
├── reports/             # Aggregate retrieval benchmark summary
├── submission/
│   └── judge_pack/      # Demo script, slides, and architecture assets
├── evaluate.py
├── compare_retrieval.py
├── requirements.txt
├── README.md
└── README_EVALUATION.md
```

## Limitations

- The bundled corpus contains three synthetic PDFs made for software testing; they are not real research papers.
- The 50-question retrieval result is measured on this small synthetic corpus and does not establish performance on a large real-world research collection.
- The full 50-question answer-generation evaluation did not complete because of provider rate limits.
- A five-question generation batch produced preliminary automated proxies only; it is too small to represent overall answer quality.
- Retrieval precision can be improved by reducing irrelevant chunks in the top results.

## Future work

- Evaluate on a larger collection of real research papers.
- Improve retrieval precision and ranking.
- Add claim-level citation validation and human-reviewed faithfulness evaluation.
- Complete end-to-end generation evaluation with an adequate API budget or a documented local model.

## Author

**Sushant Kumar**  
MCA (Data Science), NIT Patna

- GitHub: [@sushant522](https://github.com/sushant522)
- Repository: [sushant522/RAGLens](https://github.com/sushant522/RAGLens)

---

*Evidence first. Cited answers. Explicit abstention.*
