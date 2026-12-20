"""Run the labelled RAGLens benchmark documented in README.md."""
from __future__ import annotations
import argparse, csv, json, os, re, statistics, sys, time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent
DEFAULT_DATASET = ROOT / "data" / "evaluation" / "research_benchmark_24.json"
DEFAULT_INDEX = ROOT / "data" / "research_vector_index"
ABSTENTION_MARKERS = ("i cannot answer", "cannot answer this question", "not provided in the documents", "not stated in the documents", "insufficient information")

def normalize(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9%]+", " ", str(text).lower())).strip()

def is_abstention(answer: str) -> bool:
    value = normalize(answer)
    return any(normalize(marker) in value for marker in ABSTENTION_MARKERS)

def source_matches(actual: str, expected: str) -> bool:
    return Path(str(actual).replace("\\", "/")).name.lower().endswith(expected.lower())

def chunk_is_relevant(chunk: dict[str, Any], case: dict[str, Any]) -> bool:
    meta = chunk.get("metadata") or {}
    source = str(meta.get("source", ""))
    page = meta.get("page")
    return any(source_matches(source, s) for s in case["relevant_sources"]) and page in case["relevant_pages"]

def retrieval_metrics(rows: list[dict[str, Any]], k: int) -> dict[str, float]:
    answerable = [r for r in rows if r["answerable"]]
    if not answerable:
        return {"hit_rate_at_k": 0.0, "precision_at_k": 0.0, "recall_at_k": 0.0}
    hits, precisions, recalls = 0, [], []
    for row in answerable:
        relevant = row["relevant_retrieved"]
        total_relevant = max(1, row["relevant_total_chunks"])
        hits += int(relevant > 0)
        precisions.append(relevant / max(1, min(k, row["retrieved_count"])))
        recalls.append(min(1.0, relevant / total_relevant))
    n = len(answerable)
    return {"hit_rate_at_k": hits/n, "precision_at_k": statistics.mean(precisions), "recall_at_k": statistics.mean(recalls)}

def expected_terms_match(answer: str, terms: list[str]) -> bool:
    normalized = normalize(answer)
    return bool(terms) and any(normalize(term) in normalized for term in terms)

def display_metric(value: float | None) -> str:
    """Format optional metrics safely when a partial run has no eligible samples."""
    return f"{value:.3f}" if value is not None else "N/A (not measured in this partial run)"

def run(args: argparse.Namespace) -> int:
    # Import runtime dependencies only when executing the evaluation.
    from dotenv import load_dotenv
    load_dotenv(ROOT / ".env", override=False)
    from src.embeddings.embedder import EmbeddingGenerator
    from src.retrieval.vector_store import VectorStore
    from src.generation.answer_generator import AnswerGenerator
    from src.evaluation.faithfulness import faithfulness_proxy
    
    dataset_path = Path(args.dataset)
    index_path = Path(args.index)
    dataset = json.loads(dataset_path.read_text(encoding="utf-8"))
    cases = dataset["questions"]
    if not cases:
        raise ValueError("The evaluation dataset contains no questions.")
    if any("id" not in c or "question" not in c or "answerable" not in c for c in cases):
        raise ValueError("Every benchmark question needs id, question, and answerable fields.")
    answerable_count = sum(bool(c["answerable"]) for c in cases)
    unanswerable_count = len(cases) - answerable_count
    if answerable_count == 0 or unanswerable_count == 0:
        raise ValueError("Benchmark must include both answerable and unanswerable questions.")

    embedder = EmbeddingGenerator()
    embedder.warm_up()
    store = VectorStore.load(index_path, dimension=embedder.embedding_dimension)
    if store.total_documents == 0:
        raise RuntimeError("The saved FAISS index is empty.")
    provider = os.getenv("LLM_PROVIDER", "groq").strip().lower()
    generator = None if args.skip_generation else AnswerGenerator(provider=provider, max_output_tokens=512, temperature=0.1)
    
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / "evaluation_results.csv"
    checkpoint_path = output_dir / ("evaluation_generation_checkpoint.csv" if generator else "evaluation_results.csv")
    rows = []
    completed_ids = set()
    if args.resume and checkpoint_path.exists():
        with checkpoint_path.open("r", newline="", encoding="utf-8-sig") as f:
            for saved in csv.DictReader(f):
                # Resume only when the saved row belongs to this benchmark.
                if saved.get("id") in {c["id"] for c in cases}:
                    saved["answerable"] = str(saved.get("answerable", "")).lower() == "true"
                    for key in ("retrieved_count", "relevant_retrieved", "relevant_total_chunks", "generation_seconds", "embedding_retrieval_seconds"):
                        try: saved[key] = float(saved[key]) if "." in str(saved[key]) else int(saved[key])
                        except (TypeError, ValueError): pass
                    for key in ("hit_at_k", "abstained", "answer_correct_proxy", "evidence_support_proxy", "citation_supported"):
                        if saved.get(key) in ("True", "False"):
                            saved[key] = saved[key] == "True"
                    rows.append(saved)
                    completed_ids.add(saved["id"])
        print(f"Resuming: {len(completed_ids)} previously completed questions will be skipped.")

    api_calls_this_run = 0
    paused_for_rate_limit = False
    for number, case in enumerate(cases, 1):
        if case["id"] in completed_ids:
            continue
        if generator and args.max_calls is not None and api_calls_this_run >= args.max_calls:
            print(f"API call budget reached ({args.max_calls}). Checkpoint saved; rerun with --resume to continue.")
            break
        start = time.perf_counter()
        qvec = embedder.generate_query_embedding(case["question"])
        retrieved = (
            store.hybrid_search(case["question"], qvec, top_k=args.top_k)
            if args.retrieval_mode == "hybrid"
            else store.search(qvec, top_k=args.top_k)
        )
        embedding_and_retrieval = time.perf_counter() - start
        relevant_retrieved = sum(chunk_is_relevant(doc, case) for doc in retrieved)
        # Count relevant chunks in the full saved index, not just the top-k.
        relevant_total = sum(chunk_is_relevant(doc, case) for doc in store.documents)
        if relevant_total == 0 and case["answerable"]:
            raise ValueError(f"No indexed chunk matches labelled evidence for {case['id']}. Check index source names/pages.")

        answer, sources, generation_seconds = "", [], 0.0
        generation_model_used = getattr(generator, "model_name", None) if generator else None
        if generator:
            gen_start = time.perf_counter()
            try:
                result = generator.generate_answer(case["question"], retrieved)
                api_calls_this_run += 1
            except RuntimeError as exc:
                generation_seconds = time.perf_counter() - gen_start
                message = str(exc).lower()
                if "rate limit" in message or "429" in message or "quota" in message:
                    paused_for_rate_limit = True
                    print(f"\nProvider rate limit reached at {case['id']}. Completed results are checkpointed; rerun with --resume later.")
                    break
                raise
            generation_seconds = time.perf_counter() - gen_start
            answer = result.get("answer", "")
            sources = result.get("sources", [])
            generation_model_used = result.get("model", generation_model_used)
        abstained = is_abstention(answer) if generator else None
        answer_correct = (not case["answerable"] and abstained) if generator else None
        if generator and case["answerable"]:
            answer_correct = expected_terms_match(answer, case["required_terms"])
        # Transparent lexical proxy: checks required reference terms appear in retrieved evidence.
        evidence_text = " ".join(str(d.get("text", "")) for d in retrieved)
        evidence_support = (not case["answerable"]) or expected_terms_match(evidence_text, case["required_terms"])
        faithfulness = faithfulness_proxy(answer, evidence_text) if generator else {
            "faithfulness_proxy": None, "supported_claim_ratio": None,
            "claim_count": 0, "supported_claim_count": 0,
            "faithfulness_method": "not_run_without_generation",
        }
        citation_supported = None
        if generator:
            cited = re.findall(r"\[(\d+)\]", answer)
            citation_supported = False
            for cid in cited:
                pos = int(cid) - 1
                if 0 <= pos < len(sources):
                    s = sources[pos]
                    if any(source_matches(s.get("source", ""), x) for x in case["relevant_sources"]) and s.get("page") in case["relevant_pages"]:
                        citation_supported = True
                        break
        rows.append({
            "id": case["id"], "question": case["question"], "answerable": case["answerable"],
            "retrieved_count": len(retrieved), "relevant_retrieved": relevant_retrieved,
            "relevant_total_chunks": relevant_total, "hit_at_k": relevant_retrieved > 0,
            "retrieved_sources": " | ".join(f"{d.get('metadata',{}).get('source','?')} p{d.get('metadata',{}).get('page','?')}" for d in retrieved),
            "answer": answer, "abstained": abstained, "answer_correct_proxy": answer_correct,
            "evidence_support_proxy": evidence_support, "citation_supported": citation_supported,
            "generation_provider": provider if generator else None,
            "generation_model": generation_model_used,
            **faithfulness,
            "embedding_retrieval_seconds": round(embedding_and_retrieval, 4),
            "generation_seconds": round(generation_seconds, 4),
        })
        print(f"[{number:02d}/{len(cases)}] {case['id']}: {'hit' if relevant_retrieved else 'MISS'}" + (f" | abstain={abstained}" if generator else ""))
        # Durable checkpoint after every completed question; safe across rate limits/crashes.
        with checkpoint_path.open("w", newline="", encoding="utf-8-sig") as f:
            writer = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
            writer.writeheader(); writer.writerows(rows)

    retrieval = retrieval_metrics(rows, args.top_k)
    answerable_rows = [r for r in rows if r["answerable"]]
    unanswerable_rows = [r for r in rows if not r["answerable"]]
    def rate(values):
        values = [v for v in values if v is not None]
        return sum(bool(v) for v in values)/len(values) if values else None
    def mean_value(values):
        values = [float(v) for v in values if v not in (None, "")]
        return statistics.mean(values) if values else None
    benchmark_answerable_count = sum(bool(c["answerable"]) for c in cases)
    benchmark_unanswerable_count = len(cases) - benchmark_answerable_count
    summary = {
        "benchmark": dataset["benchmark_name"], "benchmark_version": dataset["version"],
        "run_timestamp_utc": datetime.now(timezone.utc).isoformat(), "total_questions": len(cases),
        "answerable_questions": benchmark_answerable_count, "unanswerable_questions": benchmark_unanswerable_count,
        "completed_answerable_questions": len(answerable_rows),
        "completed_unanswerable_questions": len(unanswerable_rows),
        "top_k": args.top_k, "retrieval_mode": args.retrieval_mode, "indexed_chunks": store.total_documents,
        "completed_questions": len(rows), "remaining_questions": len(cases) - len(rows),
        "generation_run_paused_for_rate_limit": paused_for_rate_limit,
        "embedding_model": embedder.model_name, "generation_provider": provider if generator else None,
        "generation_model": getattr(generator, "model_name", None) if generator else None,
        "generation_models_used": sorted({str(r.get("generation_model")) for r in rows if r.get("generation_model")}),
        "retrieval": retrieval,
        "answer_correctness_proxy_answerable": rate([r["answer_correct_proxy"] for r in answerable_rows]),
        "abstention_accuracy_unanswerable": rate([r["answer_correct_proxy"] for r in unanswerable_rows]),
        "evidence_support_proxy_answerable": rate([r["evidence_support_proxy"] for r in answerable_rows]),
        "answer_faithfulness_lexical_proxy": mean_value([r.get("faithfulness_proxy") for r in answerable_rows]),
        "mean_supported_claim_ratio": mean_value([r.get("supported_claim_ratio") for r in answerable_rows]),
        "faithfulness_method": "lexical_overlap_proxy_not_semantic_entailment",
        "citation_support_rate": rate([r["citation_supported"] for r in rows]),
        "mean_generation_seconds": statistics.mean([r["generation_seconds"] for r in rows]) if generator else None,
        "notes": [
            "Answer correctness is a required-term lexical proxy, not a human or LLM semantic judgement.",
            "Evidence support proxy checks expected terms in retrieved text; it is not a full faithfulness judge.",
            "Citation support checks whether any cited source ID maps to a labelled relevant source/page; it does not prove every claim is cited.",
            "Precision/recall are chunk-level using labelled relevant source/page pairs; multiple chunks from one page can count as relevant.",
            "Unanswerable questions may retrieve topically related pages; abstention is assessed separately from retrieval hit rate."
        ]
    }
    (output_dir / "evaluation_report.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    if generator:
        # Keep a resumable checkpoint on partial runs; publish the canonical CSV only when complete.
        if len(rows) == len(cases):
            import shutil
            shutil.copy2(checkpoint_path, csv_path)
        elif checkpoint_path.exists():
            print(f"Generation checkpoint preserved: {checkpoint_path}")

    missed = [r for r in answerable_rows if not r["hit_at_k"]]
    bad_abstentions = [r for r in unanswerable_rows if generator and not r["abstained"]]
    analysis_lines = [
        "# RAGLens — Failure Analysis",
        "",
        f"- Benchmark: {dataset.get('benchmark_name', 'Unnamed')} ({dataset.get('version', 'unversioned')})",
        f"- Progress: {len(rows)}/{len(cases)} questions completed ({len(cases) - len(rows)} remaining)",
        f"- Completed question split: {len(answerable_rows)} answerable, {len(unanswerable_rows)} unanswerable",
        f"- Run status: {'PAUSED — provider rate limit' if paused_for_rate_limit else ('INCOMPLETE' if len(rows) < len(cases) else 'COMPLETE')}",
        f"- Retrieval: {args.retrieval_mode}, top_k={args.top_k}",
        f"- Hit Rate@{args.top_k}: {display_metric(retrieval['hit_rate_at_k'])}",
        f"- Precision@{args.top_k}: {display_metric(retrieval['precision_at_k'])}",
        f"- Recall@{args.top_k}: {display_metric(retrieval['recall_at_k'])}",
        "", "## Retrieval failures",
    ]
    if missed:
        analysis_lines.extend([f"- **{r['id']}** — {r['question']} (no labelled relevant chunk in top {args.top_k})" for r in missed])
    else:
        analysis_lines.append("- No answerable question missed its labelled evidence at this cutoff.")
    analysis_lines.extend(["", "## Abstention failures", ""])
    if generator:
        if bad_abstentions:
            analysis_lines.extend([f"- **{r['id']}** — {r['question']} (model answered instead of abstaining)" for r in bad_abstentions])
        else:
            analysis_lines.append("- No unanswerable question was answered by the model in this run.")
    else:
        analysis_lines.append("- Not measured: run without --skip-generation to evaluate abstention.")
    analysis_lines.extend(["", "## Interpretation and limitations",
        "- Answer correctness is a required-term lexical proxy; it is not human-graded semantic accuracy.",
        "- Answer faithfulness is reported as a sentence-level lexical-overlap proxy; it is not semantic entailment and can produce false positives/negatives.",
        "- Evidence support is a required-term lexical proxy and does not prove every generated claim is entailed by evidence.",
        "- Citation support checks whether a cited source/page matches the benchmark label; it does not score claim-level citation completeness.",
        "- Review every listed failure against the source PDF before making a model-quality claim.",
        "- This run evaluates the bundled 24-paper research corpus benchmark; generated-answer metrics are lexical diagnostics and require human review for stronger claims.",
    ])
    (output_dir / "failure_analysis.md").write_text("\n".join(analysis_lines) + "\n", encoding="utf-8")
    print("\n=== RAGLens Evaluation Summary ===")
    print(f"Questions completed: {len(rows)}/{len(cases)} ({len(answerable_rows)} answerable / {len(unanswerable_rows)} unanswerable completed) | mode={args.retrieval_mode} | top_k={args.top_k}")
    print(f"Hit Rate@{args.top_k}: {display_metric(retrieval['hit_rate_at_k'])}")
    print(f"Precision@{args.top_k}: {display_metric(retrieval['precision_at_k'])}")
    print(f"Recall@{args.top_k}: {display_metric(retrieval['recall_at_k'])}")
    if generator:
        print(f"Answer correctness proxy (answerable): {display_metric(summary['answer_correctness_proxy_answerable'])}")
        print(f"Abstention accuracy (unanswerable): {display_metric(summary['abstention_accuracy_unanswerable'])}")
        print(f"Evidence support proxy: {display_metric(summary['evidence_support_proxy_answerable'])}")
        print(f"Citation support rate: {display_metric(summary['citation_support_rate'])}")
    print(f"\nSaved: {output_dir / 'evaluation_report.json'}")
    print(f"Saved: {output_dir / 'evaluation_results.csv'}")
    return 0

def main():
    parser=argparse.ArgumentParser(description="Evaluate RAGLens against the 24-paper research benchmark.")
    parser.add_argument("--top-k",type=int,default=5)
    parser.add_argument("--retrieval-mode", choices=["semantic", "hybrid"], default="hybrid")
    parser.add_argument("--dataset",default=str(DEFAULT_DATASET))
    parser.add_argument("--index",default=str(DEFAULT_INDEX))
    parser.add_argument("--output",default=str(ROOT/"reports"/"research_evaluation"))
    parser.add_argument("--skip-generation",action="store_true",help="Run retrieval-only metrics; no LLM API calls.")
    parser.add_argument("--max-calls", type=int, default=None, help="Maximum generation API calls in this run (e.g. 5).")
    parser.add_argument("--resume", action="store_true", help="Resume from completed rows in the selected output directory.")
    args=parser.parse_args()
    if args.top_k < 1: parser.error("--top-k must be at least 1")
    if args.max_calls is not None and args.max_calls < 1: parser.error("--max-calls must be at least 1")
    raise SystemExit(run(args))

if __name__ == "__main__": main()
