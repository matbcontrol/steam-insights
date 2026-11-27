"""Tests run without network, models or API keys: a tiny corpus and fake embedder/reranker."""

import hashlib

import numpy as np
import pytest

from steam_insights import corpus

DAY = 86400
PATCH = 1_780_000_000

REVIEWS = [
    {
        "id": "1",
        "appid": 892970,
        "text": "Game crashes every time I enter the swamp, so many bugs",
        "voted_up": False,
        "created": PATCH - 2 * DAY,
        "votes_up": 3,
        "playtime_h": 10.0,
        "url": "u1",
    },
    {
        "id": "2",
        "appid": 892970,
        "text": "Beautiful biomes and building, best survival game",
        "voted_up": True,
        "created": PATCH - 3 * DAY,
        "votes_up": 1,
        "playtime_h": 50.0,
        "url": "u2",
    },
    {
        "id": "3",
        "appid": 892970,
        "text": "After the patch my fps dropped, terrible stutter and lag",
        "voted_up": False,
        "created": PATCH + 1 * DAY,
        "votes_up": 0,
        "playtime_h": 80.0,
        "url": "u3",
    },
    {
        "id": "4",
        "appid": 892970,
        "text": "New biome is great, lots of fresh content to explore",
        "voted_up": True,
        "created": PATCH + 2 * DAY,
        "votes_up": 5,
        "playtime_h": 120.0,
        "url": "u4",
    },
    {
        "id": "5",
        "appid": 2767030,
        "text": "Battle pass prices are a cash grab, skins cost too much",
        "voted_up": False,
        "created": PATCH + 2 * DAY,
        "votes_up": 9,
        "playtime_h": 30.0,
        "url": "u5",
    },
    {
        "id": "6",
        "appid": 2767030,
        "text": "Strategists need a nerf, balance is awful this season",
        "voted_up": False,
        "created": PATCH + 3 * DAY,
        "votes_up": 2,
        "playtime_h": 200.0,
        "url": "u6",
    },
]

PATCHES = [
    {
        "appid": 892970,
        "game": "Valheim",
        "patch_id": "p1",
        "title": "Patch 1.0",
        "date": PATCH,
        "url": "n1",
        "before": {
            "start": PATCH - 7 * DAY,
            "end": PATCH - 1,
            "fetched": 2,
            "kept": 2,
            "summary": {"total_positive": 60, "total_negative": 40},
        },
        "after": {
            "start": PATCH,
            "end": PATCH + 7 * DAY,
            "fetched": 2,
            "kept": 2,
            "summary": {"total_positive": 30, "total_negative": 70},
        },
    }
]


class FakeEmbedder:
    """Bag of hashed words, enough to make dense search deterministic."""

    def embed(self, texts):
        for t in texts:
            v = np.zeros(64, dtype=np.float32)
            for w in t.lower().split():
                v[int(hashlib.md5(w.strip(".,").encode()).hexdigest(), 16) % 64] += 1
            n = np.linalg.norm(v)
            yield v / n if n else v


class FakeReranker:
    def rerank(self, query, docs):
        q = set(query.lower().split())
        return [float(len(q & set(d.lower().split()))) for d in docs]


class FakeQdrant:
    """Brute-force stand-in for QdrantClient.query_points over the test corpus."""

    def __init__(self, docs, embedder):
        self.docs = docs
        self.vecs = list(embedder.embed([d["text"] for d in docs]))

    def query_points(self, collection, query, limit, query_filter=None):
        class P:
            def __init__(self, rid):
                self.payload = {"rid": rid}

        class R:
            points: list

        scores = [float(np.dot(query, v)) for v in self.vecs]
        allowed = set(range(len(self.docs)))
        if query_filter is not None:
            for c in query_filter.must:
                if c.match is not None:
                    allowed &= {i for i, d in enumerate(self.docs) if d[c.key] == c.match.value}
                if c.range is not None:
                    lo, hi = c.range.gte or 0, c.range.lte or 2**31
                    allowed &= {i for i, d in enumerate(self.docs) if lo <= d[c.key] <= hi}
        order = sorted(allowed, key=lambda i: -scores[i])[:limit]
        r = R()
        r.points = [P(self.docs[i]["id"]) for i in order]
        return r


@pytest.fixture(autouse=True)
def tiny_corpus(monkeypatch):
    for fn in (corpus.reviews, corpus.patches, corpus.news):
        fn.cache_clear()
    monkeypatch.setattr(corpus, "reviews", lambda: REVIEWS)
    monkeypatch.setattr(corpus, "patches", lambda: PATCHES)
    monkeypatch.setattr(corpus, "news", list)


@pytest.fixture
def retriever():
    from steam_insights.retrieval import Retriever

    emb = FakeEmbedder()
    return Retriever(REVIEWS, embedder=emb, reranker=FakeReranker(), qdrant=FakeQdrant(REVIEWS, emb))
