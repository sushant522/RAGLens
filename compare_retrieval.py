"""Compare retrieval cutoffs without calling the generation model.

Run: python -m compare_retrieval --top-k 3 5
"""
from __future__ import annotations
import argparse
import csv
import json
import statistics
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent
DEFAULT_DATASET = ROOT / "data" / "evaluation" / "benchmark_50.json"
DEFAULT_INDEX = ROOT / "data" / "vector_index"
DEFAULT_OUTPUT = ROOT / "reports"


def source_matches(actual: str, expected: str) -> bool:
    return Path(str(actual).replace("\\", "/")).name.lower().endswith(expected.lower())


def is_relevant(chunk: dict[str, Any], case: dict[str, Any]) -> bool:
    metadata = chunk.get("metadata") or {}
    return (
        any(source_matches(metadata.get("source", ""), source) for source in case["relevant_sources"])
        and metadata.get("page") in case["relevant_pages"]
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Compare RAG retrieval cutoffs on the labelled benchmark.")
    parser.add_argument("--top-k", nargs="+", type=int, default=[3, 5], help="Cutoffs to compare, e.g. --top-k 3 5")
    parser.add_argument("--modes", nargs="+", choices=["semantic", "hybrid"], default=["semantic", "hybrid"], help="Retrieval modes to compare")
    parser.add_argument("--dataset", default=str(DEFAULT_DATASET))
    parser.add_argument("--index", default=str(DEFAULT_INDEX))
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT))
    args = parser.parse_args()
    if not args.top_k or any(k < 1 for k in args.top_k):
        parser.error("Every --top-k value must be at least 1")
    cutoffs = sorted(set(args.top_k))

    from dotenv import load_dotenv
    load_dotenv(ROOT / ".env", override=False)
    from src.embeddings.embedder import EmbeddingGenerator
    from src.retrieval.vector_store import VectorStore

    dataset = json.loads(Path(args.dataset).read_text(encoding="utf-8"))
    cases = dataset["questions"]
    embedder = EmbeddingGenerator()
    embedder.warm_up()
    store = VectorStore.load(args.index, dimension=embedder.embedding_dimension)
    max_k = min(max(cutoffs), store.total_documents)
    rows: list[dict[str, Any]] = []
    mode_rows: dict[str, list[dict[str, Any]]] = {mode: [] for mode in args.modes}
    relevant_counts: dict[str, tuple[int, int]] = {}

    for number, case in enumerate(cases, 1):
        query_vector = embedder.generate_query_embedding(case["question"])
        semantic_ranked = store.search(query_vector, top_k=store.total_documents)
        ranked_by_mode = {"semantic": semantic_ranked}
        if "hybrid" in args.modes:
            ranked_by_mode["hybrid"] = store.hybrid_search(case["question"], query_vector, top_k=store.total_documents)
        if "semantic" not in args.modes:
            ranked_by_mode.pop("semantic", None)
        ranked = ranked_by_mode[args.modes[0]]
        relevant_total = sum(is_relevant(doc, case) for doc in store.documents)
        relevant_counts[case["id"]] = (relevant_total, len(ranked))
        target_ranks = [rank for rank, doc in enumerate(ranked, 1) if is_relevant(doc, case)]
        for mode, mode_ranked in ranked_by_mode.items():
            mode_target_ranks = [rank for rank, doc in enumerate(mode_ranked, 1) if is_relevant(doc, case)]
            mode_row = {"id": case["id"], "question": case["question"], "answerable": bool(case["answerable"]), "expected_evidence_rank": min(mode_target_ranks) if mode_target_ranks else None}
            for k in cutoffs:
                selected_mode = mode_ranked[:k]
                found_mode = sum(is_relevant(doc, case) for doc in selected_mode)
                mode_row[f"hit_at_{k}"] = bool(found_mode) if case["answerable"] else None
                mode_row[f"precision_at_{k}"] = found_mode / max(1, len(selected_mode)) if case["answerable"] else None
                mode_row[f"recall_at_{k}"] = min(1.0, found_mode / max(1, relevant_total)) if case["answerable"] else None
            mode_rows[mode].append(mode_row)
        row: dict[str, Any] = {
            "id": case["id"],
            "question": case["question"],
            "answerable": bool(case["answerable"]),
            "expected_evidence_rank": min(target_ranks) if target_ranks else None,
            "all_relevant_chunk_ranks": ";".join(map(str, target_ranks)),
            "relevant_chunks_in_index": relevant_total,
            "top_results": " | ".join(
                f"rank {rank}: {doc.get('metadata', {}).get('source', '?')} p{doc.get('metadata', {}).get('page', '?')} score={doc.get('score', 0):.4f}"
                for rank, doc in enumerate(ranked[:max_k], 1)
            ),
        }
        for k in cutoffs:
            selected = ranked[:k]
            found = sum(is_relevant(doc, case) for doc in selected)
            row[f"hit_at_{k}"] = bool(found) if case["answerable"] else None
            row[f"precision_at_{k}"] = found / max(1, len(selected)) if case["answerable"] else None
            row[f"recall_at_{k}"] = min(1.0, found / max(1, relevant_total)) if case["answerable"] else None
        rows.append(row)
        status = f"relevant rank={min(target_ranks)}" if target_ranks else "NO LABELLED CHUNK IN INDEX"
        print(f"[{number:02d}/{len(cases)}] {case['id']}: {status}")

    answerable = [row for row in rows if row["answerable"]]
    summary: dict[str, Any] = {
        "benchmark": dataset.get("benchmark_name"),
        "benchmark_version": dataset.get("version"),
        "embedding_model": embedder.model_name,
        "indexed_chunks": store.total_documents,
        "answerable_questions": len(answerable),
        "unanswerable_questions": len(rows) - len(answerable),
        "cutoff_comparison": {},
        "mode_comparison": {},
        "question_diagnostics": {
            row["id"]: {
                "question": row["question"],
                "expected_evidence_rank": row["expected_evidence_rank"],
                "all_relevant_chunk_ranks": row["all_relevant_chunk_ranks"],
                "relevant_chunks_in_index": row["relevant_chunks_in_index"],
            }
            for row in rows if row["id"] == "solar_10"
        },
        "interpretation": "Retrieval-only comparison. No LLM generation or answer-quality judgement is performed. The mode_comparison object contains the authoritative per-mode metrics.",
    }
    for k in cutoffs:
        summary["cutoff_comparison"][str(k)] = {
            "hit_rate_at_k": statistics.mean([float(row[f"hit_at_{k}"]) for row in answerable]),
            "precision_at_k": statistics.mean([row[f"precision_at_{k}"] for row in answerable]),
            "recall_at_k": statistics.mean([row[f"recall_at_{k}"] for row in answerable]),
            "missed_answerable_questions": [row["id"] for row in answerable if not row[f"hit_at_{k}"]],
        }

    for mode, mode_data in mode_rows.items():
        mode_answerable = [row for row in mode_data if row["answerable"]]
        summary["mode_comparison"][mode] = {}
        for k in cutoffs:
            summary["mode_comparison"][mode][str(k)] = {
                "hit_rate_at_k": statistics.mean([float(row[f"hit_at_{k}"]) for row in mode_answerable]),
                "precision_at_k": statistics.mean([row[f"precision_at_{k}"] for row in mode_answerable]),
                "recall_at_k": statistics.mean([row[f"recall_at_{k}"] for row in mode_answerable]),
                "missed_answerable_questions": [row["id"] for row in mode_answerable if not row[f"hit_at_{k}"]],
                "solar_10_rank": next((row["expected_evidence_rank"] for row in mode_data if row["id"] == "solar_10"), None),
            }

    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    (output / "retrieval_comparison.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    csv_path = output / "retrieval_comparison.csv"
    comparison_rows = []
    for mode, mode_data in mode_rows.items():
        for row in mode_data:
            comparison_rows.append({"mode": mode, **row})
    with csv_path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(comparison_rows[0].keys()))
        writer.writeheader()
        writer.writerows(comparison_rows)

    print("\n=== Retrieval Mode and Cutoff Comparison ===")
    for mode in args.modes:
        for k in cutoffs:
            metrics = summary["mode_comparison"][mode][str(k)]
            print(f"{mode} top_k={k}: Hit Rate={metrics['hit_rate_at_k']:.3f} | Precision={metrics['precision_at_k']:.3f} | Recall={metrics['recall_at_k']:.3f} | solar_10 rank={metrics['solar_10_rank']}")
    print(f"\nSolar_10 semantic diagnostic: {summary['question_diagnostics'].get('solar_10', 'not found')}")
    print(f"Saved: {output / 'retrieval_comparison.json'}")
    print(f"Saved: {csv_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
