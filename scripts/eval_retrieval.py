"""hit@k and MRR for dense, BM25, hybrid and hybrid + reranker on eval/retrieval_queries.jsonl.

Each query is a hand-written paraphrase of one review; that review is the single relevant document
(known-item search). Other reviews that say the same thing count as misses, so scores are a lower bound.
Writes eval/results/retrieval.json and prints a markdown table.
"""

import json
import statistics
import time
from pathlib import Path

from steam_insights.corpus import read_jsonl
from steam_insights.retrieval import load_reranker, load_retriever

ROOT = Path(__file__).resolve().parents[1]
KS = (1, 3, 5, 10)


def evaluate(retriever, queries, mode: str) -> dict:
    ranks, lat = [], []
    for q in queries:
        t0 = time.perf_counter()
        hits = retriever.search(q["query"], k=10, mode=mode, appid=q.get("appid"))
        lat.append(time.perf_counter() - t0)
        ids = [h.id for h in hits]
        ranks.append(ids.index(q["review_id"]) + 1 if q["review_id"] in ids else None)
    out = {f"hit@{k}": sum(1 for r in ranks if r and r <= k) / len(ranks) for k in KS}
    out["mrr@10"] = sum(1 / r for r in ranks if r) / len(ranks)
    out["p50_latency_ms"] = round(statistics.median(lat) * 1000)
    return out


def main() -> None:
    queries = read_jsonl(ROOT / "eval" / "retrieval_queries.jsonl")
    retriever = load_retriever(with_reranker=False)
    results = {}
    for mode in ("bm25", "dense", "hybrid"):
        results[mode] = evaluate(retriever, queries, mode)
    for label, model in (
        ("hybrid + bge-reranker-base", "BAAI/bge-reranker-base"),
        ("hybrid + ms-marco-MiniLM-L-6", "Xenova/ms-marco-MiniLM-L-6-v2"),
    ):
        retriever.reranker = load_reranker(model)
        results[label] = evaluate(retriever, queries, "hybrid_rerank")

    out_dir = ROOT / "eval" / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "retrieval.json").write_text(
        json.dumps({"n_queries": len(queries), "results": results}, indent=2), encoding="utf-8"
    )
    cols = [f"hit@{k}" for k in KS] + ["mrr@10", "p50_latency_ms"]
    print(f"n = {len(queries)}\n")
    print("| mode | " + " | ".join(cols) + " |")
    print("|---" * (len(cols) + 1) + "|")
    for mode, r in results.items():
        print(
            f"| {mode} | "
            + " | ".join(f"{r[c]:.3f}" if c != "p50_latency_ms" else str(r[c]) for c in cols)
            + " |"
        )


if __name__ == "__main__":
    main()
