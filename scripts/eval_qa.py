"""Evaluate the agent on eval/qa.jsonl.

  uv run python scripts/eval_qa.py run ollama      # answers from local Qwen; numeric questions graded by rules
  uv run python scripts/eval_qa.py run gemini      # answers from the cloud model (paid)
  uv run python scripts/eval_qa.py judge ollama    # LLM judge on every answer of a finished run (paid)

Rules grade the 38 questions with a numeric, topic or date reference (steam_insights.grading).
The judge, a different and stronger cloud model, compares each answer with the reference and key facts.
Files: eval/results/qa_<provider>.jsonl (per question) and qa_<provider>_summary.json.
"""

import json
import statistics
import sys
from pathlib import Path

from steam_insights.corpus import read_jsonl
from steam_insights.grading import grade

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "eval" / "results"
SCORE = {"correct": 1.0, "partial": 0.5, "incorrect": 0.0}

JUDGE = """You grade an analytics assistant. Compare the ANSWER with the REFERENCE written by a human.
Key facts that a correct answer must contain: {facts}
Rules: numbers may be rounded (0.43 = 43%); extra correct detail is fine; a wrong number, a wrong
direction of change or a missing key fact lowers the grade.
Return only JSON: {{"verdict": "correct" | "partial" | "incorrect", "reason": "<one sentence>"}}

QUESTION: {question}
REFERENCE: {reference}
ANSWER: {answer}"""


def accuracy(rows: list[dict], key: str) -> float | None:
    graded = [r for r in rows if r.get(key)]
    if not graded:
        return None
    return round(sum(SCORE.get(r[key]["verdict"], 0) for r in graded) / len(graded), 3)


def run(provider: str) -> None:
    from steam_insights.agent import Agent
    from steam_insights.llm import get_chat_model
    from steam_insights.retrieval import load_retriever

    questions = read_jsonl(ROOT / "eval" / "qa.jsonl")
    agent = Agent(get_chat_model(provider), load_retriever())
    RES.mkdir(parents=True, exist_ok=True)
    with (RES / f"qa_{provider}.jsonl").open("w", encoding="utf-8") as f:
        for i, q in enumerate(questions, 1):
            try:
                out = agent.ask(q["question"])
            except Exception as e:  # noqa: BLE001  a crash counts as a wrong answer, not a skipped one
                out = {
                    "answer": "",
                    "error": repr(e),
                    "citations": [],
                    "latency_s": None,
                    "cost_usd": 0.0,
                    "input_tokens": 0,
                    "output_tokens": 0,
                    "tool_calls": [],
                }
            row = {"id": q["id"], "type": q["type"], **out, "rule_grade": grade(q, out["answer"])}
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            f.flush()
            verdict = (row["rule_grade"] or {}).get("verdict", "-")
            print(
                f"{i}/{len(questions)} {q['type']} {verdict} {out.get('latency_s')}s",
                file=sys.stderr,
                flush=True,
            )
    summarize(provider)


def judge(provider: str) -> None:
    """Grade every answer with the judge model. Saves after each answer and skips graded ones,
    so a run stopped by a rate limit can be resumed."""
    from steam_insights.config import settings
    from steam_insights.llm import cost_usd, get_chat_model, model_name

    llm = get_chat_model("gemini", settings.judge_model)
    name = model_name(llm)
    questions = {q["id"]: q for q in read_jsonl(ROOT / "eval" / "qa.jsonl")}
    path = RES / f"qa_{provider}.jsonl"
    rows = read_jsonl(path)
    for r in rows:
        if r.get("judge_grade"):
            continue
        q = questions[r["id"]]
        try:
            msg = llm.invoke(
                JUDGE.format(
                    facts="; ".join(q.get("key_facts", [])),
                    question=q["question"],
                    reference=q["reference"],
                    answer=r["answer"] or "(no answer)",
                )
            )
        except Exception as e:  # noqa: BLE001  rate limit or outage: keep what is graded so far
            print(f"judge stopped at {r['id']}: {str(e)[:120]}", file=sys.stderr)
            break
        raw = msg.content if isinstance(msg.content, str) else "".join(p.get("text", "") for p in msg.content)
        raw = raw.strip().removeprefix("```json").removeprefix("```").removesuffix("```")
        try:
            r["judge_grade"] = json.loads(raw)
        except ValueError:
            r["judge_grade"] = {"verdict": "incorrect", "reason": f"unparseable judge output: {raw[:80]}"}
        u = msg.usage_metadata or {}
        r["judge_grade"].update(
            model=name, cost_usd=cost_usd(name, u.get("input_tokens", 0), u.get("output_tokens", 0))
        )
        path.write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in rows), encoding="utf-8")
    summarize(provider)


def summarize(provider: str) -> None:
    rows = read_jsonl(RES / f"qa_{provider}.jsonl")
    questions = {q["id"]: q for q in read_jsonl(ROOT / "eval" / "qa.jsonl")}
    for r in rows:  # rules are cheap, so they are re-applied to the stored answers every time
        r["rule_grade"] = grade(questions[r["id"]], r["answer"])
    lat = sorted(r["latency_s"] for r in rows if r["latency_s"] is not None)
    cites = [c for r in rows for c in r["citations"]]
    types = sorted({r["type"] for r in rows})
    summary = {
        "provider": provider,
        "model": next((r["model"] for r in rows if r.get("model")), None),
        "n": len(rows),
        "errors": sum("error" in r for r in rows),
        "empty_answers": sum(not r["answer"].strip() for r in rows),
        "rule_accuracy": accuracy(rows, "rule_grade"),
        "rule_graded": sum(bool(r.get("rule_grade")) for r in rows),
        "rule_accuracy_by_type": {
            t: accuracy([r for r in rows if r["type"] == t], "rule_grade") for t in types
        },
        "judge_accuracy": accuracy(rows, "judge_grade"),
        "judge_accuracy_by_type": {
            t: accuracy([r for r in rows if r["type"] == t], "judge_grade") for t in types
        },
        "answers_with_citations": sum(bool(r["citations"]) for r in rows),
        "citation_validity": round(sum(c["valid"] for c in cites) / len(cites), 3) if cites else None,
        "avg_tool_calls": round(sum(len(r["tool_calls"]) for r in rows) / len(rows), 2),
        "p50_latency_s": round(statistics.median(lat), 1) if lat else None,
        "p95_latency_s": round(lat[int(0.95 * (len(lat) - 1))], 1) if lat else None,
        "agent_cost_usd": round(sum(r["cost_usd"] for r in rows), 4),
        "tokens_in_out": [sum(r["input_tokens"] for r in rows), sum(r["output_tokens"] for r in rows)],
    }
    judged = [r for r in rows if r.get("judge_grade")]
    if judged:
        summary["judge_model"] = judged[0]["judge_grade"].get("model")
        summary["judge_cost_usd"] = round(sum(r["judge_grade"].get("cost_usd", 0) for r in judged), 4)
        both = [r for r in judged if r.get("rule_grade")]
        if both:
            agree = sum(r["rule_grade"]["verdict"] == r["judge_grade"]["verdict"] for r in both)
            summary["judge_rule_agreement"] = f"{agree}/{len(both)}"
    (RES / f"qa_{provider}_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    {"run": run, "judge": judge, "summary": summarize}[sys.argv[1]](sys.argv[2])
