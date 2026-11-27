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


def label(rows: list[dict], batch: int = 25) -> tuple[list[list[str]], dict]:
    llm = get_chat_model("gemini")
    out: list[list[str]] = []
    tin = tout = 0
    t0 = time.perf_counter()
    for i in range(0, len(rows), batch):
        chunk = rows[i : i + batch]
        text = "\n".join(f"[{j}] {r['text'][:1200]}" for j, r in enumerate(chunk))
        msg = llm.invoke(PROMPT.format(reviews=text))
        u = msg.usage_metadata or {}
        tin += u.get("input_tokens", 0)
        tout += u.get("output_tokens", 0)
        raw = msg.content if isinstance(msg.content, str) else "".join(p.get("text", "") for p in msg.content)
        raw = raw.strip().removeprefix("```json").removeprefix("```").removesuffix("```")
        try:
            parsed = {x["i"]: [t for t in x["topics"] if t in TOPICS] for x in json.loads(raw)}
        except (ValueError, KeyError, TypeError):
            parsed = {}
        out.extend(parsed.get(j, []) for j in range(len(chunk)))
        print(f"{i + len(chunk)}/{len(rows)}", file=sys.stderr, flush=True)
    name = model_name(llm)
    stats = {
        "model": name,
        "input_tokens": tin,
        "output_tokens": tout,
        "cost_usd": round(cost_usd(name, tin, tout), 4),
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
