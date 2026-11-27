"""Download English reviews around two major patches per game, plus official announcements.

For each game the two longest patch announcements of the last year are chosen and reviews
are collected for 7 days before and 7 days after each one (capped per window).
Raw API pages are cached in data/cache, so re-running costs no requests.
Output: data/reviews.jsonl, data/news.jsonl, data/patches.json
"""

import json
import sys
import time

from steam_insights.config import GAMES, settings
from steam_insights.steam_client import SteamClient, pick_patches, slim_news, slim_review

WINDOW = 7 * 86400


def main() -> None:
    client = SteamClient(settings.data_dir / "cache", delay_s=settings.steam_delay_s)
    now = int(time.time())
    seen: set[str] = set()
    patches_meta = []
    with (
        (settings.data_dir / "reviews.jsonl").open("w", encoding="utf-8") as rev_out,
        (settings.data_dir / "news.jsonl").open("w", encoding="utf-8") as news_out,
    ):
        for appid, meta in GAMES.items():
            news = client.news(appid)
            for item in news:
                news_out.write(json.dumps(slim_news(appid, item), ensure_ascii=False) + "\n")
            # the after-window must be complete, so the patch is at least 7 days old
            patches = pick_patches(news, now - 365 * 86400, now - WINDOW)
            for p in patches:
                info = {
                    "appid": appid,
                    "game": meta["name"],
                    "patch_id": str(p["gid"]),
                    "title": p["title"],
                    "date": p["date"],
                    "url": p["url"],
                }
                for side, (a, b) in {
                    "before": (p["date"] - WINDOW, p["date"] - 1),
                    "after": (p["date"], p["date"] + WINDOW),
                }.items():
                    raw, summary = client.window(appid, a, b, settings.steam_window_pages)
                    kept = 0
                    for r in raw:
                        row = slim_review(appid, r)
                        if len(row["text"]) < 20 or row["id"] in seen:
                            continue
                        seen.add(row["id"])
                        rev_out.write(json.dumps(row, ensure_ascii=False) + "\n")
                        kept += 1
                    info[side] = {"start": a, "end": b, "fetched": len(raw), "kept": kept, "summary": summary}
                patches_meta.append(info)
                print(
                    f"{meta['name']} | {p['title'][:50]} | before {info['before']['kept']}"
                    f" after {info['after']['kept']}",
                    file=sys.stderr,
                    flush=True,
                )
    (settings.data_dir / "patches.json").write_text(json.dumps(patches_meta, indent=2), encoding="utf-8")
    print(f"requests made: {client.requests_made}, reviews: {len(seen)}", file=sys.stderr)


if __name__ == "__main__":
    main()
