"""Hybrid retrieval over Steam reviews: dense (Qdrant + bge-small), BM25, RRF fusion, cross-encoder rerank."""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Literal

import numpy as np
from rank_bm25 import BM25Okapi

from steam_insights.config import settings

Mode = Literal["dense", "bm25", "hybrid", "hybrid_rerank"]
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
TOKEN = re.compile(r"[a-z0-9']+")
STOP = {
    "the",
    "a",
    "an",
    "and",
    "or",
    "of",
    "to",
    "in",
    "is",
    "it",
    "i",
    "this",
    "that",
    "for",
    "on",
    "with",
    "was",
    "be",
    "are",
    "but",
    "not",
    "you",
    "my",
    "have",
    "at",
    "as",
    "so",
}


def tokenize(text: str) -> list[str]:
    return [t for t in TOKEN.findall(text.lower()) if t not in STOP]


def rrf(rankings: Iterable[list[str]], k: int = 60) -> list[str]:
    scores: dict[str, float] = {}
    for ranking in rankings:
        for rank, doc_id in enumerate(ranking):
            scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (k + rank + 1)
    return sorted(scores, key=scores.get, reverse=True)


@dataclass
class Hit:
    id: str
    score: float
    review: dict


class Retriever:
    def __init__(self, docs: list[dict], embedder=None, reranker=None, qdrant=None):
        self.docs = docs
        self.by_id = {d["id"]: d for d in docs}
        self.ids = np.array([d["id"] for d in docs])
        self.appids = np.array([d["appid"] for d in docs])
        self.created = np.array([d["created"] for d in docs])
        self.voted_up = np.array([d["voted_up"] for d in docs])
        self.bm25 = BM25Okapi([tokenize(d["text"]) or ["_"] for d in docs])
        self.embedder = embedder
        self.reranker = reranker
        self.qdrant = qdrant

    # filters -------------------------------------------------------------
    def _mask(self, appid=None, start=None, end=None, voted_up=None) -> np.ndarray:
        m = np.ones(len(self.docs), dtype=bool)
        if appid is not None:
            m &= self.appids == appid
        if start is not None:
            m &= self.created >= start
        if end is not None:
            m &= self.created <= end
        if voted_up is not None:
            m &= self.voted_up == voted_up
        return m

    def _qdrant_filter(self, appid=None, start=None, end=None, voted_up=None):
        from qdrant_client import models as qm

        must = []
        if appid is not None:
            must.append(qm.FieldCondition(key="appid", match=qm.MatchValue(value=appid)))
        if start is not None or end is not None:
            must.append(qm.FieldCondition(key="created", range=qm.Range(gte=start, lte=end)))
        if voted_up is not None:
            must.append(qm.FieldCondition(key="voted_up", match=qm.MatchValue(value=voted_up)))
        return qm.Filter(must=must) if must else None

    # retrievers ------------------------------------------------------------
    def bm25_ids(self, query: str, n: int, **flt) -> list[str]:
        scores = self.bm25.get_scores(tokenize(query))
        scores = np.where(self._mask(**flt), scores, -np.inf)
        top = np.argsort(-scores)[:n]
        return [self.ids[i] for i in top if np.isfinite(scores[i]) and scores[i] > 0]

    def dense_ids(self, query: str, n: int, **flt) -> list[str]:
        vec = next(iter(self.embedder.embed([QUERY_PREFIX + query]))).tolist()
        res = self.qdrant.query_points(
            settings.collection, query=vec, limit=n, query_filter=self._qdrant_filter(**flt)
        )
        return [p.payload["rid"] for p in res.points]

    def search(
        self, query: str, k: int = 10, mode: Mode = "hybrid_rerank", pool: int = 30, **flt
    ) -> list[Hit]:
        if mode == "bm25":
            ids = self.bm25_ids(query, k, **flt)
        elif mode == "dense":
            ids = self.dense_ids(query, k, **flt)
        else:
            fused = rrf([self.dense_ids(query, 50, **flt), self.bm25_ids(query, 50, **flt)])
            ids = fused[:k] if mode == "hybrid" else fused[:pool]
        if mode == "hybrid_rerank" and ids:
            texts = [self.by_id[i]["text"] for i in ids]
            scores = list(self.reranker.rerank(query, texts))
            order = np.argsort(-np.array(scores))[:k]
            return [Hit(ids[i], float(scores[i]), self.by_id[ids[i]]) for i in order]
        return [Hit(i, 1.0 / (r + 1), self.by_id[i]) for r, i in enumerate(ids)]


# construction -----------------------------------------------------------------


def load_embedder():
    from fastembed import TextEmbedding

    return TextEmbedding(settings.embed_model, cache_dir=str(settings.models_dir))


def load_reranker(name: str | None = None):
    from fastembed.rerank.cross_encoder import TextCrossEncoder

    return TextCrossEncoder(name or settings.rerank_model, cache_dir=str(settings.models_dir))


def qdrant_client():
    from qdrant_client import QdrantClient

    if settings.qdrant_url:
        return QdrantClient(url=settings.qdrant_url)
    return QdrantClient(path=str(settings.qdrant_path))


def build_index(docs: list[dict], batch: int = 256) -> int:
    """Embed all reviews and (re)create the Qdrant collection. Returns number of points."""
    from qdrant_client import models as qm

    embedder = load_embedder()
    client = qdrant_client()
    dim = len(next(iter(embedder.embed(["probe"]))))
    if client.collection_exists(settings.collection):
        client.delete_collection(settings.collection)
    client.create_collection(
        settings.collection, vectors_config=qm.VectorParams(size=dim, distance=qm.Distance.COSINE)
    )
    for field, schema in [("appid", "integer"), ("created", "integer"), ("voted_up", "bool")]:
        client.create_payload_index(settings.collection, field, field_schema=schema)
    for i in range(0, len(docs), batch):
        chunk = docs[i : i + batch]
        vecs = list(embedder.embed([d["text"] for d in chunk]))
        client.upsert(
            settings.collection,
            points=[
                qm.PointStruct(
                    id=int(d["id"]),
                    vector=v.tolist(),
                    payload={
                        "rid": d["id"],
                        "appid": d["appid"],
                        "created": d["created"],
                        "voted_up": d["voted_up"],
                    },
                )
                for d, v in zip(chunk, vecs)
            ],
        )
    return client.count(settings.collection).count


def load_retriever(docs: list[dict] | None = None, with_reranker: bool = True) -> Retriever:
    from steam_insights import corpus

    docs = docs if docs is not None else corpus.reviews()
    return Retriever(
        docs,
        embedder=load_embedder(),
        reranker=load_reranker() if with_reranker else None,
        qdrant=qdrant_client(),
    )
