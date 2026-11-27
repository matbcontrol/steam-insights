"""Compare topic classifiers on the hand-labelled test set: keyword baseline, LoRA Qwen 0.5B, cloud model."""

import json
from pathlib import Path

from steam_insights.analytics import tag_topics
from steam_insights.config import TOPICS
from steam_insights.corpus import read_jsonl

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "eval" / "results"


def f1_scores(gold: list[list[str]], pred: list[list[str]]) -> dict:
    per = {}
    tp_all = fp_all = fn_all = 0
    for t in TOPICS:
        tp = sum(t in g and t in p for g, p in zip(gold, pred))
        fp = sum(t not in g and t in p for g, p in zip(gold, pred))
        fn = sum(t in g and t not in p for g, p in zip(gold, pred))
        tp_all, fp_all, fn_all = tp_all + tp, fp_all + fp, fn_all + fn
        per[t] = round(2 * tp / (2 * tp + fp + fn), 3) if tp + fp + fn else 0.0
    micro = 2 * tp_all / (2 * tp_all + fp_all + fn_all) if tp_all + fp_all + fn_all else 0.0
    return {"macro_f1": round(sum(per.values()) / len(per), 3), "micro_f1": round(micro, 3), "per_topic": per}


def main() -> None:
    test = read_jsonl(ROOT / "eval" / "topics_test.jsonl")
    gold = [r["topics"] for r in test]
    RES.mkdir(parents=True, exist_ok=True)
    rows = {"keyword baseline": f1_scores(gold, [tag_topics(r["text"]) for r in test])}
    if (RES / "lora_test_predictions.json").exists():
        rows["Qwen2.5-0.5B + LoRA"] = f1_scores(
            gold, json.loads((RES / "lora_test_predictions.json").read_text())
        )
    if (RES / "topics_cloud.json").exists():
        cloud = json.loads((RES / "topics_cloud.json").read_text())
        rows[cloud["stats"]["model"] + " zero-shot"] = f1_scores(gold, cloud["predictions"])
    (RES / "topics.json").write_text(json.dumps({"n_test": len(test), "results": rows}, indent=2))
    print(f"n = {len(test)}\n")
    print("| model | macro F1 | micro F1 | " + " | ".join(TOPICS) + " |")
    print("|---" * (3 + len(TOPICS)) + "|")
    for name, r in rows.items():
        print(
            f"| {name} | {r['macro_f1']} | {r['micro_f1']} | "
            + " | ".join(str(r["per_topic"][t]) for t in TOPICS)
            + " |"
        )


if __name__ == "__main__":
    main()
