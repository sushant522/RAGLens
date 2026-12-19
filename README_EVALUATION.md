# RAGLens Evaluation Guide

## Benchmark scope

The primary benchmark is `data/evaluation/benchmark_50.json`. It contains 50 questions: 40 answerable and 10 unanswerable. It was authored for the three synthetic demonstration PDFs bundled in `data/documents/`. The earlier `benchmark_30.json` is retained as a historical development benchmark.

## Reproduce retrieval evaluation

Run from the repository root. The completed run writes `reports/evaluation_report.json` and `reports/evaluation_results.csv` (plus failure analysis, depending on evaluator version). Keep the JSON and CSV from the retrieval-only run as the detailed benchmark evidence.


```powershell
python -m evaluate --top-k 5 --retrieval-mode hybrid --skip-generation
```

This command does not call the LLM provider. It evaluates evidence retrieval against labelled source/page chunks.

## Completed 50-question hybrid retrieval run

| Metric | Result |
|---|---:|
| Questions in benchmark | 50 |
| Answerable questions used in retrieval scoring | 40 |
| Unanswerable questions | 10 |
| Retrieval mode | Hybrid (FAISS semantic + BM25 keyword, fused with RRF) |
| Cutoff | top-5 |
| Hit Rate@5 | **1.000** |
| Precision@5 | **0.360** |
| Recall@5 | **0.900** |

Interpretation: each of the 40 answerable questions retrieved at least one labelled relevant chunk in the top five. Precision of 0.360 indicates that a substantial share of retrieved chunks were not labelled relevant. Recall of 0.900 indicates that most labelled relevant chunks were retrieved. These are retrieval metrics, not answer-generation accuracy or human-graded faithfulness metrics. Unanswerable items are not included in the answerable-evidence retrieval metric denominators.

The aggregate result is recorded in `reports/retrieval_benchmark_summary.json` and `reports/retrieval_benchmark_summary.csv`. These files contain aggregate metrics only. The evaluator also writes the detailed run outputs `reports/evaluation_report.json` and `reports/evaluation_results.csv`; commit those files from your completed local retrieval-only run when they are present.

## Historical semantic baseline

The earlier 30-question semantic development benchmark produced:

| Configuration | Hit Rate | Precision | Recall |
|---|---:|---:|---:|
| Semantic, top-5 | 0.950 | 0.370 | 0.925 |
| Semantic, top-3 | 0.950 | 0.517 | 0.775 |

These results are from a different benchmark/configuration and must not be directly compared as if they were the 50-question hybrid run.

## Answer-generation evaluation status

The full 50-question generation evaluation was attempted but did not complete because the provider returned rate-limit/quota errors. A five-question batch completed and produced preliminary automated proxies:

| Proxy (first 5 questions only) | Observed value |
|---|---:|
| Answer-correctness proxy | 0.600 |
| Evidence-support proxy | 0.800 |
| Citation-support rate | 0.200 |

This tiny batch is not representative and is not a human evaluation. Do not describe these proxy values as overall accuracy, faithfulness, or citation correctness.

## Checkpoint / resume note

A resume test in the development environment reprocessed the first five questions instead of continuing from the next unanswered question. Therefore, **do not rely on checkpoint/resume to complete the remaining generation benchmark in this repository version**. The generation checkpoint is not presented as a completed 50-question result. The retrieval-only benchmark above is complete and reproducible without API calls.

## Reproduce unit tests

```powershell
python -m pytest -q
```

## Limitations

- The evaluation corpus contains three synthetic PDFs only.
- No 20+ real research-paper evaluation is claimed.
- Retrieval metrics are computed against source/page chunk labels.
- Full 50-question generation evaluation remains incomplete due to provider quota/rate limits.
- Human review is still needed to assess factual correctness, evidence sufficiency, and citation faithfulness.
