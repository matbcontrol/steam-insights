"""Embed all reviews with bge-small and load them into Qdrant (embedded mode or QDRANT_URL)."""

import time

from steam_insights import corpus
from steam_insights.retrieval import build_index


def main() -> None:
    docs = corpus.reviews()
    t0 = time.perf_counter()
    n = build_index(docs)
    print(f"indexed {n} reviews in {time.perf_counter() - t0:.0f}s")


if __name__ == "__main__":
    main()
