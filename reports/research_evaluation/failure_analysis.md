# RAGLens — Failure Analysis

- Benchmark: RAGLens 24-Paper Research Retrieval and Abstention Benchmark (1.1.0)
- Progress: 34/34 questions completed (0 remaining)
- Completed question split: 24 answerable, 10 unanswerable
- Run status: COMPLETE
- Retrieval: hybrid, top_k=5
- Hit Rate@5: 0.417
- Precision@5: 0.142
- Recall@5: 0.081

## Retrieval failures
- **paper_01_rag_original** — How does the original RAG paper combine parametric and non-parametric memory? (no labelled relevant chunk in top 5)
- **paper_02_rag_llm_survey** — Which practical challenge related to model knowledge does the RAG survey identify? (no labelled relevant chunk in top 5)
- **paper_03_ragas** — Which three aspects of a RAG pipeline does RAGAS distinguish when evaluating quality? (no labelled relevant chunk in top 5)
- **paper_04_ares** — What three dimensions does the ARES framework evaluate in RAG systems? (no labelled relevant chunk in top 5)
- **paper_05_rag_evaluation_survey** — Which three metric categories are highlighted in the RAG evaluation survey? (no labelled relevant chunk in top 5)
- **paper_06_ragtruth** — What kind of hallucinations is the RAGTruth corpus designed to analyze? (no labelled relevant chunk in top 5)
- **paper_07_self_rag** — Why can retrieving a fixed number of passages for every query be harmful? (no labelled relevant chunk in top 5)
- **paper_09_crag** — What does the CRAG retrieval evaluator produce before corrective retrieval actions are selected? (no labelled relevant chunk in top 5)
- **paper_13_rag_nlp_survey** — Which three LLM limitations are identified as motivations for RAG in the NLP survey? (no labelled relevant chunk in top 5)
- **paper_16_ragchecker** — Which parts of a RAG system are covered by RAGChecker's diagnostic metrics? (no labelled relevant chunk in top 5)
- **paper_17_atlas** — What Natural Questions result does Atlas report when trained with only 64 examples? (no labelled relevant chunk in top 5)
- **paper_20_dpr** — What is the core retrieval architecture introduced by Dense Passage Retrieval? (no labelled relevant chunk in top 5)
- **paper_21_colbertv2** — Which two techniques does ColBERTv2 combine to improve retrieval quality and space efficiency? (no labelled relevant chunk in top 5)
- **paper_24_beir** — How many publicly available datasets are included in the BEIR benchmark? (no labelled relevant chunk in top 5)

## Abstention failures

- No unanswerable question was answered by the model in this run.

## Interpretation and limitations
- Answer correctness is a required-term lexical proxy; it is not human-graded semantic accuracy.
- Answer faithfulness is reported as a sentence-level lexical-overlap proxy; it is not semantic entailment and can produce false positives/negatives.
- Evidence support is a required-term lexical proxy and does not prove every generated claim is entailed by evidence.
- Citation support checks whether a cited source/page matches the benchmark label; it does not score claim-level citation completeness.
- Review every listed failure against the source PDF before making a model-quality claim.
- This run evaluates the bundled 24-paper research corpus benchmark; generated-answer metrics are lexical diagnostics and require human review for stronger claims.
