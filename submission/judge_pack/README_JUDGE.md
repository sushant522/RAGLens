# RAGLens — Evidence-Grounded AI Research & RAG Evaluation Platform

RAGLens is a document-question-answering and evaluation platform. It ingests PDFs, preserves page-level source metadata, retrieves supporting passages, and generates answers with citations. When the supplied documents do not contain an answer, it is designed to abstain rather than invent one.

## Demonstrated workflow
1. Upload and index PDF documents.
2. Extract page text and split it into overlapping chunks.
3. Embed chunks locally with `sentence-transformers/all-MiniLM-L6-v2`.
4. Retrieve evidence using FAISS semantic search and BM25 keyword search, combined with Reciprocal Rank Fusion (RRF).
5. Generate an answer using Groq GPT-OSS (tested configuration), with Hugging Face Inference API and optional Gemini integrations also present.
6. Display citations, source pages, retrieved evidence, and latency breakdown.
7. Evaluate retrieval using a labelled benchmark and export JSON/CSV reports.

## Architecture
See `architecture.png` and `architecture.mmd`.

## Current demonstrated results
These are results observed during development on the three supplied synthetic test PDFs. They are not claims about a 20+ real-paper corpus.

### Retrieval benchmark
- Benchmark: 50 questions (40 answerable, 10 unanswerable)
- Retrieval mode: hybrid
- Cutoff: top-5
- Hit Rate@5: **1.000**
- Precision@5: **0.360**
- Recall@5: **0.900**

Interpretation: all 40 answerable benchmark questions had at least one labelled relevant chunk in the top five. Precision and recall are chunk-level source/page-label metrics. The 10 unanswerable items are not part of answerable-evidence hit-rate scoring.

### Manual end-to-end demonstrations
- Solar programme first-year electricity generation: generated **360 MWh**, citing Solar Energy PDF, page 2. Observed total latency: **1.14 s**.
- Contractor visual-inspection frequency: generated **every six months**, citing Solar Energy PDF, page 2. Observed total latency: **0.81 s**.
- Solar panel purchase price: correctly abstained because the supplied documents do not state the price. Observed total latency: **0.69 s**.

### Earlier semantic baseline (30-question development benchmark)
- top_k=5: Hit Rate 0.950, Precision 0.370, Recall 0.925.
- top_k=3: Hit Rate 0.950, Precision 0.517, Recall 0.775.
These historical results are from the earlier 30-question benchmark and must not be directly conflated with the 50-question hybrid result.

## Important evaluation limitations
- The 50-question hybrid retrieval-only evaluation completed.
- The full 50-question generation evaluation did **not** complete because of Groq rate limits/quota constraints.
- A five-request batch completed, but the evaluator summary reported an answer-correctness proxy of 0.600, evidence-support proxy of 0.800, and citation-support rate of 0.200 for that first five-question batch. These are automated proxies and the small batch is not representative.
- Do not present proxy metrics as human-graded faithfulness or correctness.
- The packaged sample corpus contains three synthetic test PDFs. The app supports PDF ingestion, but a real 20+ research-paper corpus has not been evaluated in the results above.
- Scanned/image-only PDFs may require OCR; verify extraction quality before relying on them.

## Run locally (Windows / PowerShell)
Use Python 3.12 in a virtual environment:
```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
Copy-Item .env.example .env
```
Set your provider configuration in `.env` (never commit this file):
```env
LLM_PROVIDER=groq
GROQ_API_KEY=your_key_here
GROQ_MODEL=openai/gpt-oss-120b
RAG_RETRIEVAL_MODE=hybrid
RAG_TOP_K=5
```
Start the app:
```powershell
python -m streamlit run app.py
```
Run retrieval-only benchmark (no LLM calls):
```powershell
python -m evaluate --top-k 5 --retrieval-mode hybrid --skip-generation
```
For limited API allowances, use the evaluator's supported per-run request budget and checkpoint/resume options only after confirming the current evaluator version and checkpoint behavior in your local project. Do not promise a complete 50-call generation evaluation if provider quota prevents it.

## Repository hygiene
- Keep `.env`, API keys, personal data, and confidential PDFs out of Git.
- Include `.env.example`, not `.env`.
- Keep evaluation outputs reproducible and label the dataset/corpus used.
- Before public release, inspect `git status` and the files being committed.

## Known limitations and next research steps
- Improve retrieval precision and reduce unrelated/duplicate chunks.
- Add claim-level citation validation and human-reviewed faithfulness assessment.
- Evaluate on a representative corpus of real research papers (20+ if required by the assignment).
- Complete generation evaluation under an available API budget or use a documented local/open model.
