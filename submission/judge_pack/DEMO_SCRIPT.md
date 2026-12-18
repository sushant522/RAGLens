# RAGLens — 4-minute judge demo script

## 0:00–0:25 | Opening
"RAGLens is an evidence-grounded research assistant. Instead of only generating an answer, it retrieves supporting passages from uploaded PDFs, shows source pages, and can abstain when the documents do not contain the answer."

## 0:25–0:55 | Architecture
"PDF text is extracted page by page, divided into overlapping chunks, and embedded locally using Sentence Transformers. FAISS performs semantic retrieval, BM25 finds keyword matches, and Reciprocal Rank Fusion combines their rankings. The selected evidence is passed to the language model, and the UI displays the answer with source pages and evidence."

## 0:55–1:45 | Demonstration 1 — factual answer
Upload/use the Solar Energy test PDF and ask:
"How much electricity did the solar programme generate during its first full year of operation?"
Expected demonstrated answer: 360 MWh, with Solar Energy PDF, page 2.
Mention the observed example latency: 1.14 seconds. Do not imply this is a guaranteed latency.

## 1:45–2:25 | Demonstration 2 — targeted evidence
Ask:
"How often does the contractor perform a visual inspection?"
Expected demonstrated answer: every six months, citing Solar Energy PDF, page 2.
Mention the observed example latency: 0.81 seconds.

## 2:25–2:55 | Demonstration 3 — abstention
Ask:
"What was the purchase price of the solar panels?"
Expected demonstrated behavior: the system says it cannot answer from the provided documents.
Explain that abstention is important because the source does not disclose the price.

## 2:55–3:35 | Evaluation
"The 50-question retrieval benchmark contains 40 answerable and 10 unanswerable questions. With hybrid retrieval at top-5, the observed retrieval-only metrics were Hit Rate 1.00, Precision 0.36, and Recall 0.90. These are retrieval metrics, not end-to-end answer-quality scores."

## 3:35–4:00 | Limitations and close
"The full 50-question generation evaluation was not completed because of provider rate limits. The current benchmark uses three synthetic test PDFs, so broader evaluation on real research papers remains future work. Our next priorities are higher retrieval precision, claim-level citation checks, and evaluation on a larger real research corpus."

## Presenter reminders
- Keep `.env` and API keys off-screen.
- Preload the app and PDFs before recording.
- Use the three prepared questions exactly.
- Show the cited source page and retrieved evidence, not just the generated answer.
- If the provider rate-limits during the demo, use previously captured genuine screenshots/results and clearly label them as recorded runs.
- Do not claim the 50-question generation evaluation is complete.
