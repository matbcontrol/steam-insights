import json
from functools import lru_cache
from pathlib import Path

from steam_insights.config import GAMES, settings


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


@lru_cache
def reviews() -> list[dict]:
    return read_jsonl(settings.data_dir / "reviews.jsonl")


@lru_cache
def news() -> list[dict]:
    return read_jsonl(settings.data_dir / "news.jsonl")


@lru_cache
def patches() -> list[dict]:
    path = settings.data_dir / "patches.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else []


def game_id(name_or_id: str | int) -> int | None:
    """Resolve a game by appid or case-insensitive name fragment."""
    if isinstance(name_or_id, int) or str(name_or_id).isdigit():
        return int(name_or_id) if int(name_or_id) in GAMES else None
    needle = str(name_or_id).lower().strip()
    for appid, meta in GAMES.items():
        if needle in meta["name"].lower():
            return appid
    return None
