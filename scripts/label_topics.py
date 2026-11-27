"""Topic data for the LoRA classifier.

  split   : sample a hand-label test set (eval/topics_test_todo.jsonl) and a disjoint train pool
  silver  : label the train pool with the cloud model -> data/topics_train.jsonl   (paid API calls)
  cloud   : run the cloud model zero-shot on the hand-labelled test set -> eval/results/topics_cloud.json (paid)

Hand labels go to eval/topics_test.jsonl: {"id", "text", "topics": [...]}.
"""

import json
import random
import sys
import time
from pathlib import Path

from steam_insights import corpus
from steam_insights.config import TOPICS
from steam_insights.llm import cost_usd, get_chat_model, model_name

ROOT = Path(__file__).resolve().parents[1]
PROMPT = """Classify each Steam review into zero or more topics.
Topics:
- bugs: crashes, glitches, broken features, save loss, disconnects caused by bugs
- balance: weapon/hero/enemy strength, nerfs/buffs, difficulty, matchmaking fairness, grind
- monetization: prices, battle pass, microtransactions, paid DLC, pay to win
- performance: FPS, stutter, optimisation, lag, server latency, loading times
- content: amount or quality of content, updates, maps, endgame, repetitiveness, story
Return only JSON: a list of objects {{"i": <index>, "topics": [...]}} for every review, same order.

Reviews:
{reviews}"""


def split(n_test: int = 200, n_train: int = 3000, seed: int = 0) -> None:
    rows = [r for r in corpus.reviews() if 40 <= len(r["text"]) <= 1500]
    rng = random.Random(seed)
    rng.shuffle(rows)
    # two thirds negative in the test set: complaints carry most topics
    neg = [r for r in rows if not r["voted_up"]]
    pos = [r for r in rows if r["voted_up"]]
    test = neg[: n_test * 2 // 3] + pos[: n_test - n_test * 2 // 3]
    test_ids = {r["id"] for r in test}
    train = [r for r in rows if r["id"] not in test_ids][:n_train]
    with (ROOT / "eval" / "topics_test_todo.jsonl").open("w", encoding="utf-8") as f:
        for r in test:
            f.write(json.dumps({"id": r["id"], "text": r["text"], "topics": []}, ensure_ascii=False) + "\n")
    with (ROOT / "data" / "topics_pool.jsonl").open("w", encoding="utf-8") as f:
        for r in train:
            f.write(json.dumps({"id": r["id"], "text": r["text"]}, ensure_ascii=False) + "\n")
    print(f"test {len(test)}, train pool {len(train)}")


def label(rows: list[dict], batch: int = 25, min_interval_s: float = 5.0) -> tuple[list[list[str]], dict]:
    """Label rows in batches. Each batch answer is cached on disk, calls are spaced to stay under the
    free tier's 15 requests a minute, and a 429 waits a minute and retries."""
    import hashlib

    llm = get_chat_model("gemini")
    name = model_name(llm)
    cache = ROOT / "data" / "label_cache"
    cache.mkdir(parents=True, exist_ok=True)
    out: list[list[str]] = []
    tin = tout = calls = 0
    last = 0.0
    t0 = time.perf_counter()
    for i in range(0, len(rows), batch):
        chunk = rows[i : i + batch]
        text = "\n".join(f"[{j}] {r['text'][:1200]}" for j, r in enumerate(chunk))
        prompt = PROMPT.format(reviews=text)
        path = cache / (hashlib.sha1((name + prompt).encode()).hexdigest() + ".json")
        if path.exists():
            hit = json.loads(path.read_text(encoding="utf-8"))
        else:
            for attempt in range(6):
                time.sleep(max(0.0, min_interval_s - (time.perf_counter() - last)))
                last = time.perf_counter()
                try:
                    msg = llm.invoke(prompt)
                    break
                except Exception as e:  # noqa: BLE001
                    if "429" not in str(e) or attempt == 5:
                        raise
                    print("rate limited, waiting 60 s", file=sys.stderr, flush=True)
                    time.sleep(60)
            u = msg.usage_metadata or {}
            raw = (
                msg.content
                if isinstance(msg.content, str)
                else "".join(p.get("text", "") for p in msg.content)
            )
            hit = {"raw": raw, "in": u.get("input_tokens", 0), "out": u.get("output_tokens", 0)}
            path.write_text(json.dumps(hit), encoding="utf-8")
            calls += 1
        tin += hit["in"]
        tout += hit["out"]
        raw = hit["raw"].strip().removeprefix("```json").removeprefix("```").removesuffix("```")
        try:
            parsed = {x["i"]: [t for t in x["topics"] if t in TOPICS] for x in json.loads(raw)}
        except (ValueError, KeyError, TypeError):
            parsed = {}
        out.extend(parsed.get(j, []) for j in range(len(chunk)))
        print(f"{i + len(chunk)}/{len(rows)}", file=sys.stderr, flush=True)
    stats = {
        "model": name,
        "input_tokens": tin,
        "output_tokens": tout,
        "cost_usd_at_paid_prices": round(cost_usd(name, tin, tout), 4),
        "api_calls_this_run": calls,
        "seconds": round(time.perf_counter() - t0, 1),
    }
    return out, stats


def silver() -> None:
    rows = corpus.read_jsonl(ROOT / "data" / "topics_pool.jsonl")
    labels, stats = label(rows)
    with (ROOT / "data" / "topics_train.jsonl").open("w", encoding="utf-8") as f:
        for r, t in zip(rows, labels):
            f.write(json.dumps({**r, "topics": t}, ensure_ascii=False) + "\n")
    print(stats)


def cloud() -> None:
    rows = corpus.read_jsonl(ROOT / "eval" / "topics_test.jsonl")
    labels, stats = label(rows)
    out = ROOT / "eval" / "results" / "topics_cloud.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"stats": stats, "predictions": labels}, indent=1), encoding="utf-8")
    print(stats)


if __name__ == "__main__":
    {"split": split, "silver": silver, "cloud": cloud}[sys.argv[1]]()
