# 🔎 RAGLens
### Evidence-Grounded AI Research & RAG Evaluation Platform

RAGLens is an AI-powered document question-answering platform. Upload PDF documents, ask questions across their content, and receive answers grounded in retrieved evidence with source and page-level citations.

It combines semantic search, BM25 keyword retrieval, FAISS vector search, and large language models to make document-based research more transparent and measurable.

## ✨ Features

- **PDF ingestion:** Upload and index multiple PDF documents.
- **Semantic retrieval:** Embed document chunks using Sentence Transformers.
- **Hybrid retrieval:** Combine semantic search and BM25 using Reciprocal Rank Fusion (RRF).
- **FAISS vector search:** Retrieve semantically similar content efficiently.
- **LLM answer generation:** Generate answers from retrieved context using Groq-hosted models.
- **Evidence and citations:** Show supporting passages, document names, and page numbers.
- **Abstention:** Return an explicit “cannot answer from the provided documents” response when evidence is insufficient.
- **Evaluation:** Measure retrieval using Hit Rate@K, Precision@K, and Recall@K.

## 🧱 Architecture

```text
             PDF Documents
                   |
                   v
            Text Extraction
                   |
                   v
              Chunking
                   |
          +--------+--------+
          |                 |
          v                 v
     Embeddings          BM25 Index
          |
          v
      FAISS Index
          |
          +--------+
                   |
            Hybrid Retrieval
               (RRF)
                   |
                   v
           Retrieved Evidence
                   |
                   v
            LLM Generation
                   |
                   v
          Answer + Citations
                   |
                   v
             Streamlit UI
```

## 🛠️ Tech Stack

| Component | Technology |
|---|---|
| Language | Python |
| UI | Streamlit |
| PDF processing | PyMuPDF |
| Embeddings | Sentence Transformers |
| Embedding model | `sentence-transformers/all-MiniLM-L6-v2` |
| Vector search | FAISS |
| Keyword search | BM25 |
| Rank fusion | Reciprocal Rank Fusion (RRF) |
| Generation | Groq API |
| Testing | pytest |
| Evaluation | Python, Pandas |

## 📊 Retrieval Evaluation

The included retrieval benchmark contains **50 questions: 40 answerable and 10 unanswerable**. The reported hybrid retrieval results use `top_k=5`.

| Metric | Result |
|---|---:|
| Hit Rate@5 | 1.000 |
| Precision@5 | 0.360 |
| Recall@5 | 0.900 |

**How to read these results:** all 40 answerable questions retrieved at least one labelled relevant chunk in the top five. Precision indicates that some retrieved chunks are irrelevant, while recall measures the coverage of labelled relevant chunks.

> These are retrieval-only results, not full answer-generation accuracy or human-graded faithfulness results. The evaluator's retrieval metrics exclude unanswerable questions from their scoring denominators.

## 🚀 Run Locally

### 1. Clone the repository

```bash
git clone https://github.com/sushant522/RAGLens.git
cd RAGLens
```

### 2. Create and activate a virtual environment

Windows PowerShell:

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure your API key

Create a `.env` file in the project root:

```env
GROQ_API_KEY=your_groq_api_key
```

Keep your API key private. Do not commit `.env` to GitHub.

### 5. Start RAGLens

```bash
python -m streamlit run app.py
```

Open the local URL shown in the terminal.

## 🧪 Tests and Evaluation

Run the unit tests:

```bash
python -m pytest -q
```

Run the 50-question hybrid retrieval evaluation:

```bash
python -m evaluate --top-k 5 --retrieval-mode hybrid --skip-generation
```

Generation evaluation makes external API calls and may be constrained by provider rate limits. It is not required to run the retrieval-only benchmark.

## 📁 Project Structure

```text
RAGLens/
├── app.py
├── src/
│   ├── ingestion/
│   ├── retrieval/
│   └── generation/
├── tests/
├── data/
│   ├── documents/
│   └── vector_index/
├── reports/
├── evaluate.py
├── requirements.txt
└── README.md
```

## ⚠️ Limitations

- The bundled demonstration corpus contains three **synthetic PDFs** created for software testing; they are not real research papers.
- The 50-question retrieval benchmark measures retrieval against labelled chunks in that test corpus. It does not establish performance on a large real-world research-paper collection.
- Full 50-question answer-generation evaluation was not completed because of API rate limits.
- Retrieval precision can be improved by reducing irrelevant chunks in the top results.
- The reported metrics are automated benchmark metrics and should not be presented as human-verified answer correctness.

## 🔭 Future Work

- Evaluate on a larger collection of real research papers.
- Improve retrieval precision and ranking quality.
- Expand answer correctness, evidence support, and citation-faithfulness evaluation.
- Add broader document-format support and larger benchmark datasets.

## 👨‍💻 Author

**Sushant Kumar**  
MCA (Data Science), NIT Patna

- **GitHub:** [@sushant522](https://github.com/sushant522)
- **Project repository:** [sushant522/RAGLens](https://github.com/sushant522/RAGLens)

---

*Built to make document-based AI research more transparent, evidence-grounded, and measurable.*
