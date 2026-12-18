# RAGLens Evaluation Guide

The default benchmark is `data/evaluation/benchmark_50.json` (40 answerable, 10 unanswerable), built from the three supplied synthetic test PDFs. `benchmark_30.json` is retained for continuity with the first development baseline.

## Recommended run order

1. Unit tests and retrieval-only benchmark: `python -m evaluate --top-k 5 --retrieval-mode hybrid --skip-generation`
2. Full generation / abstention check: `python -m evaluate --top-k 5 --retrieval-mode hybrid` (50 model calls).
3. Retrieval comparison: `python -m compare_retrieval --top-k 3 5 --modes semantic hybrid` (no model calls).

The evaluator writes JSON and CSV metrics plus `failure_analysis.md`. Precision and recall are chunk-level source/page-label metrics. Answer correctness, evidence support, and citation support are automated proxies, not full semantic/human faithfulness scores. Manually inspect cited source passages for high-stakes claims.

The initial user-run 30-question semantic baseline at top_k=5 was: Hit Rate 0.950, Precision 0.370, Recall 0.925. At top_k=3 it was: Hit Rate 0.950, Precision 0.517, Recall 0.775. These are historical development observations from the supplied 30-question benchmark, not results for the new 50-question benchmark or hybrid retrieval.


## Limited API quota: checkpoint and resume

For a provider account with a small request allowance, run generation in batches. Example for five successful responses per run:

```powershell
python -m evaluate --top-k 5 --retrieval-mode hybrid --max-calls 5
python -m evaluate --top-k 5 --retrieval-mode hybrid --max-calls 5 --resume
```

Completed generation rows are saved after every question to `reports/evaluation_generation_checkpoint.csv`. If a 429/quota error occurs, the run stops without discarding completed rows. Run again later with `--resume`. The final `reports/evaluation_results.csv` is written when the full benchmark completes. The five-call setting is an example budget, not a claim about the provider's quota; confirm your account's current limits.
