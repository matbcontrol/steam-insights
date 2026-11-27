"""Deterministic analytics the agent calls as tools: patch windows, sentiment shift, complaint topics."""

from __future__ import annotations

import re

from steam_insights import corpus
from steam_insights.config import GAMES, TOPICS

# Keyword baseline for topic tagging. A review may carry several topics.
# The fine-tuned classifier (notebooks/lora_topics.ipynb) is compared against this baseline.
LEXICON: dict[str, list[str]] = {
    "bugs": [
        r"\bbugs?\b",
        r"\bbugged\b",
        r"\bglitch",
        r"\bcrash",
        r"\bbroken\b",
        r"\bdisconnect",
        r"\bfreez",
        r"\bsave (file|corrupt)",
        r"\bsoftlock",
        r"\berror\b",
    ],
    "balance": [
        r"\bbalanc",
        r"\bnerf",
        r"\bbuff",
        r"\bover ?powered\b",
        r"\bop\b",
        r"\bmeta\b",
        r"\bmatchmaking\b",
        r"\bsbmm\b",
        r"\bdifficulty\b",
        r"\btoo (hard|easy)\b",
        r"\bgrind",
    ],
    "monetization": [
        r"\bmonetiz",
        r"\bmicrotransaction",
        r"\bp2w\b",
        r"\bpay ?to ?win\b",
        r"\bbattle ?pass",
        r"\bskins? (cost|price)",
        r"\bpaywall",
        r"\bgacha\b",
        r"\bprices?\b",
        r"\$\d+",
        r"\bcash ?grab",
        r"\bdlc\b",
        r"\bpremium currency\b",
    ],
    "performance": [
        r"\bfps\b",
        r"\bframe ?rate",
        r"\bstutter",
        r"\blag",
        r"\boptimi[sz]",
        r"\bperformance\b",
        r"\bserver(s)? (are|is) (down|bad|trash)",
        r"\bping\b",
        r"\bloading times?\b",
        r"\bvram\b",
    ],
    "content": [
        r"\bcontent\b",
        r"\bnothing to do\b",
        r"\bnew (map|maps|biome|biomes|hero|heroes|mission|weapons?)\b",
        r"\bendgame\b",
        r"\bupdates?\b",
        r"\brepetitive\b",
        r"\bboring\b",
        r"\bstory\b",
        r"\broadmap\b",
    ],
}
_COMPILED = {t: [re.compile(p, re.IGNORECASE) for p in pats] for t, pats in LEXICON.items()}


def tag_topics(text: str) -> list[str]:
    return [t for t in TOPICS if any(p.search(text) for p in _COMPILED[t])]


def _select(appid: int, start: int, end: int) -> list[dict]:
    return [r for r in corpus.reviews() if r["appid"] == appid and start <= r["created"] <= end]


def window_stats(appid: int, start: int, end: int) -> dict:
    rows = _select(appid, start, end)
    neg = [r for r in rows if not r["voted_up"]]
    topic_counts = {t: 0 for t in TOPICS}
    for r in neg:
        for t in tag_topics(r["text"]):
            topic_counts[t] += 1
    return {
        "reviews": len(rows),
        "positive_share": round(sum(r["voted_up"] for r in rows) / len(rows), 3) if rows else None,
        "negative_reviews": len(neg),
        "complaint_topic_share": {
            t: round(c / len(neg), 3) if neg else None for t, c in topic_counts.items()
        },
    }


def list_patches(appid: int | None = None) -> list[dict]:
    return [
        {
            "patch_id": p["patch_id"],
            "game": p["game"],
            "appid": p["appid"],
            "title": p["title"],
            "date": p["date"],
            "url": p["url"],
        }
        for p in corpus.patches()
        if appid is None or p["appid"] == appid
    ]


def find_patch(query: str, appid: int | None = None) -> dict | None:
    """Resolve a patch by id, release date (YYYY-MM-DD) or a fragment of its title such as '7.2.0'."""
    import time

    cands = [p for p in corpus.patches() if appid is None or p["appid"] == appid]
    q = str(query).strip().lower()
    for p in cands:
        if p["patch_id"] == q:
            return p
    for p in cands:
        if time.strftime("%Y-%m-%d", time.gmtime(p["date"])) in q:
            return p
    tokens = [t for t in re.findall(r"[a-z0-9.]+", q) if t not in {"patch", "update", "version", "the", "v"}]
    scored = [(sum(t in p["title"].lower() for t in tokens), p) for p in cands]
    scored = [x for x in scored if x[0] > 0]
    return max(scored, key=lambda x: x[0])[1] if scored else None


def compare_patch(patch_id: str) -> dict:
    """Sentiment and complaint topics for 7 days before vs 7 days after a patch.

    Shares from Steam's own window summary (all reviews in the window) are reported next to
    shares in the sampled corpus, because large games are capped at 800 reviews per window.
    """
    p = next((x for x in corpus.patches() if x["patch_id"] == str(patch_id)), None)
    if p is None:
        return {"error": f"unknown patch {patch_id}"}
    out = {"game": p["game"], "patch": p["title"], "date": p["date"], "url": p["url"]}
    for side in ("before", "after"):
        w = p[side]
        s = w.get("summary", {})
        total = (s.get("total_positive") or 0) + (s.get("total_negative") or 0)
        sample = window_stats(p["appid"], w["start"], w["end"])
        # v2: only one positive share is returned. In v1 the capped sample's share sat next to Steam's
        # and both models quoted the two conflicting numbers.
        out[side] = {
            "total_reviews": total or None,
            "positive_share": round(s["total_positive"] / total, 3) if total else None,
            "complaint_topics": {
                "negative_reviews_read": sample["negative_reviews"],
                "share_of_negative_reviews": sample["complaint_topic_share"],
            },
        }
    return out


def topic_shares(appid: int, start: int | None = None, end: int | None = None) -> dict:
    start = start or 0
    end = end or 2**31
    return {"game": GAMES[appid]["name"], **window_stats(appid, start, end)}
