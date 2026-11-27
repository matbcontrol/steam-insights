"""Polite client for the public Steam review and news endpoints with an on-disk cache.

The store-domain appreviews URL was retired on 22.10.2026. Reviews now come from
IUserReviewsService/GetAppReviews, which needs no key and accepts date ranges.
"""

from __future__ import annotations

import hashlib
import json
import re
import time
from pathlib import Path

import httpx

REVIEWS_URL = "https://api.steampowered.com/IUserReviewsService/GetAppReviews/v1/"
NEWS_URL = "https://api.steampowered.com/ISteamNews/GetNewsForApp/v2/"
USER_AGENT = "steam-insights/0.1 (portfolio research project)"

FILTER_RECENT = 1
PURCHASE_ALL = 1
PATCH_TITLE = re.compile(r"patch|update|season|hotfix|version|\bv?\d+\.\d+", re.IGNORECASE)


class SteamClient:
    def __init__(self, cache_dir: Path, delay_s: float = 1.5, client: httpx.Client | None = None):
        self.cache_dir = cache_dir
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.delay_s = delay_s
        self.http = client or httpx.Client(timeout=30, headers={"User-Agent": USER_AGENT})
        self._last_call = 0.0
        self.requests_made = 0

    def _cached_get(self, url: str, params: dict) -> dict:
        key = hashlib.sha1((url + json.dumps(params, sort_keys=True)).encode()).hexdigest()
        path = self.cache_dir / f"{key}.json"
        if path.exists():
            return json.loads(path.read_text(encoding="utf-8"))
        for attempt in range(5):
            wait = self.delay_s - (time.monotonic() - self._last_call)
            if wait > 0:
                time.sleep(wait)
            self._last_call = time.monotonic()
            self.requests_made += 1
            resp = self.http.get(url, params=params)
            if resp.status_code == 429 or resp.status_code >= 500:
                time.sleep(15 * (attempt + 1))
                continue
            resp.raise_for_status()
            data = resp.json()
            path.write_text(json.dumps(data), encoding="utf-8")
            return data
        raise RuntimeError(f"Steam request failed after retries: {url}")

    def reviews_page(self, appid: int, cursor: str, start: int, end: int, language: str = "english") -> dict:
        params = {
            "appid": appid,
            "filter": FILTER_RECENT,
            "languages[0]": language,
            "purchase_type": PURCHASE_ALL,
            "num_per_page": 100,
            "filter_offtopic_activity": "false",
            "date_range_start": start,
            "date_range_end": end,
            "cursor": cursor,
        }
        return self._cached_get(REVIEWS_URL, params).get("response", {})

    def window(self, appid: int, start: int, end: int, max_pages: int) -> tuple[list[dict], dict]:
        """Reviews created in [start, end], newest first, plus the first page summary."""
        cursor, out, summary = "*", [], {}
        for page in range(max_pages):
            data = self.reviews_page(appid, cursor, start, end)
            if page == 0:
                summary = {**data.get("query_summary", {}), "total_matching": data.get("total_matching")}
            reviews = data.get("reviews") or []
            if not reviews:
                break
            out.extend(reviews)
            new_cursor = data.get("cursor")
            if not new_cursor or new_cursor == cursor:
                break
            cursor = new_cursor
        return out, summary

    def news(self, appid: int, count: int = 100) -> list[dict]:
        params = {
            "appid": appid,
            "count": count,
            "maxlength": 0,
            "format": "json",
            "feeds": "steam_community_announcements",
        }
        return self._cached_get(NEWS_URL, params).get("appnews", {}).get("newsitems", [])


def pick_patches(news: list[dict], since: int, until: int, n: int = 2, min_gap_days: int = 30) -> list[dict]:
    """Choose the n longest patch-like announcements in [since, until], at least min_gap_days apart."""
    cands = [
        x
        for x in news
        if since <= x.get("date", 0) <= until
        and (PATCH_TITLE.search(x.get("title", "")) or "patchnotes" in x.get("tags", []))
        and "hotfix" not in x.get("title", "").lower()
    ]
    cands.sort(key=lambda x: len(x.get("contents", "")), reverse=True)
    chosen: list[dict] = []
    for c in cands:
        if all(abs(c["date"] - p["date"]) >= min_gap_days * 86400 for p in chosen):
            chosen.append(c)
        if len(chosen) == n:
            break
    return sorted(chosen, key=lambda x: x["date"])


def slim_review(appid: int, r: dict, max_chars: int = 2000) -> dict:
    author = r.get("author", {})
    return {
        "id": str(r["recommendationid"]),
        "appid": appid,
        "text": (r.get("review") or "").strip()[:max_chars],
        "voted_up": bool(r.get("voted_up")),
        "created": int(r["timestamp_created"]),
        "votes_up": int(r.get("votes_up", 0)),
        "playtime_h": round(author.get("playtime_at_review", 0) / 60, 1),
        "url": f"https://steamcommunity.com/profiles/{author.get('steamid')}/recommended/{appid}/",
    }


def slim_news(appid: int, n: dict, max_chars: int = 8000) -> dict:
    return {
        "id": str(n["gid"]),
        "appid": appid,
        "title": n.get("title", ""),
        "date": int(n.get("date", 0)),
        "url": n.get("url", ""),
        "tags": n.get("tags", []),
        "text": (n.get("contents") or "")[:max_chars],
    }
