# RAGLens — RAG Answer Quality Lab

**Evidence-grounded question answering and evaluation over 24 research papers**

RAGLens is a reproducible Retrieval-Augmented Generation (RAG) application. It processes a curated corpus of 24 open-access research papers, retrieves relevant evidence using dense and lexical search, generates cited answers with Groq, and evaluates retrieval, answer support, citations, and abstention.

## Assignment requirements

| Requirement | Project evidence |
|---|---|
| RAG Q&A over 20+ documents | 24 PDFs in `data/research_corpus/` |
| Retrieval evaluation | `evaluate.py` and the labelled 34-question benchmark |
| Answer faithfulness evaluation | `src/evaluation/faithfulness.py` and generated-answer metrics |
| Application | `app.py` (Streamlit) |
| Public repository and run instructions | This README |
| Evaluation results | `reports/research_evaluation/evaluation_results.csv` and `evaluation_report.json` |
| Failure analysis | `reports/research_evaluation/failure_analysis.md` |
| Submission explanation and AI disclosure | `SUBMISSION_WRITEUP.md` and `AI_ASSISTANCE_AND_HONESTY.md` |

## Architecture

1. **Ingestion:** PyMuPDF extracts text page by page from the 24 research PDFs.
2. **Chunking:** Text is split into overlapping chunks while retaining source and page metadata.
3. **Embeddings:** Sentence Transformers generates local embeddings using `sentence-transformers/all-MiniLM-L6-v2`.
4. **Retrieval:** FAISS performs dense retrieval; BM25 performs lexical retrieval; Reciprocal Rank Fusion combines the rankings.
5. **Generation:** Groq generates answers grounded only in retrieved evidence.
6. **Citations and abstention:** Answers cite retrieved source IDs. The assistant abstains when evidence is insufficient.
7. **Evaluation:** The benchmark measures source/page retrieval, lexical answer proxies, citation support, and abstention.

## Project structure

```text
RAGLens/
├── app.py
├── evaluate.py
├── requirements.txt
├── README.md
├── .env.example
├── .gitignore
├── AI_ASSISTANCE_AND_HONESTY.md
├── SUBMISSION_WRITEUP.md
├── src/
│   ├── embeddings/
│   ├── evaluation/
│   ├── generation/
│   ├── ingestion/
│   ├── preprocessing/
│   └── retrieval/
├── data/
│   ├── documents/CORPUS_MANIFEST.csv
│   ├── research_corpus/          # 24 research-paper PDFs
│   ├── research_vector_index/    # FAISS index and chunk metadata
│   └── evaluation/               # labelled benchmark
├── tests/
└── reports/
    ├── FINAL_RAGLENS_EVALUATION.md
    └── research_evaluation/
        ├── evaluation_results.csv
        ├── evaluation_report.json
        └── failure_analysis.md
```

## Requirements

- Python 3.10–3.12
- Groq API key for answer generation
- Internet access for the first download of the local embedding model
- CPU inference is supported; a local GPU is not required

Hugging Face is used to download the Sentence Transformers embedding model. Answer generation uses the Groq API; no Hugging Face Inference API token is required.

## Setup (Windows PowerShell)

### 1. Create and activate a virtual environment

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### 2. Configure Groq

```powershell
Copy-Item .env.example .env
```

Edit `.env` and set your own key:

```dotenv
LLM_PROVIDER=groq
GROQ_API_KEY=your_groq_api_key
GROQ_MODEL=openai/gpt-oss-120b
```

Never commit `.env` or place API keys in source code. The `.gitignore` file excludes local secrets.

### 3. Launch the application

```powershell
python -m streamlit run app.py
```

### 4. Run the tests

```powershell
python -m pytest -q
```

### 5. Run retrieval-only evaluation

This does not make generation API calls:

```powershell
python evaluate.py --top-k 5 --retrieval-mode hybrid --skip-generation
```

### 6. Run generated-answer evaluation

```powershell
python evaluate.py --top-k 5 --retrieval-mode hybrid
```

The evaluator checkpoints completed questions. If the provider rate limit interrupts a run, continue with:

```powershell
python evaluate.py --top-k 5 --retrieval-mode hybrid --resume
```

Use the same provider, benchmark, index, and output directory when resuming. Do not combine generated answers from different providers in one evaluation.

## Final evaluation results

The completed run used Groq with `openai/gpt-oss-120b`, hybrid retrieval, Top-K 5, 3,045 indexed chunks, and all 34 benchmark questions (24 answerable and 10 unanswerable).

| Metric | Final result |
|---|---:|
| Questions completed | 34 / 34 |
| Hit Rate@5 | 0.417 |
| Precision@5 | 0.142 |
| Recall@5 | 0.081 |
| Answer correctness proxy (answerable) | 0.417 |
| Abstention accuracy (unanswerable) | 1.000 |
| Evidence support proxy | 0.625 |
| Citation support rate | 0.147 |
| Lexical faithfulness proxy | 1.000 |

The full question-level output is in `reports/research_evaluation/evaluation_results.csv`; aggregate metrics and run configuration are in `reports/research_evaluation/evaluation_report.json`. The consolidated report is `reports/FINAL_RAGLENS_EVALUATION.md`, and the failure analysis is `reports/research_evaluation/failure_analysis.md`.

## Evaluation methodology and limitations

- **Hit Rate@K:** proportion of answerable questions with at least one labelled relevant source/page chunk in the top K.
- **Precision@K:** fraction of retrieved top-K chunks that match labelled source/page pairs.
- **Recall@K:** fraction of all labelled relevant chunks in the saved index retrieved in the top K.
- **Answer correctness proxy:** checks for expected reference terms; it is not human-graded semantic correctness.
- **Evidence support proxy:** checks expected terms in retrieved evidence; it does not prove semantic entailment.
- **Lexical faithfulness proxy:** sentence-level lexical overlap with retrieved evidence. It is not a semantic faithfulness judge and can produce false positives or false negatives.
- **Citation support rate:** checks whether at least one citation maps to a labelled relevant source/page; it does not prove that every claim is correctly cited.
- **Abstention accuracy:** measures whether the generator abstains on unanswerable benchmark questions.

The final run achieved 100% abstention accuracy on the 10 unanswerable controls. Retrieval Hit Rate@5 was 0.417, indicating that relevant evidence retrieval remains an area for improvement. The lexical faithfulness proxy must not be described as human-verified or semantic entailment.

## Reproducibility

- The source PDFs and SHA-256 manifest are included.
- The benchmark labels 24 answerable questions and 10 unanswerable controls.
- The saved FAISS index and aligned chunk metadata are included.
- Tests can be run with `python -m pytest -q`.
- Evaluation can be reproduced using the commands above and the submitter's own Groq API key.

## Author

**Sushant Kumar**  
MCA (Data Science), NIT Patna  
GitHub: [@sushant522](https://github.com/sushant522)
