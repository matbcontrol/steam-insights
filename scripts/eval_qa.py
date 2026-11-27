"""Run the agent on eval/qa.jsonl with one provider and grade answers with an LLM judge.

  uv run python scripts/eval_qa.py ollama      # local Qwen through Ollama
  uv run python scripts/eval_qa.py gemini      # cloud model (paid)

The judge (cloud model) compares each answer with the hand-written reference answer and key facts.
Writes eval/results/qa_<provider>.jsonl (per question) and qa_<provider>_summary.json.
"""

import json
import statistics
import sys
from pathlib import Path

from steam_insights.agent import Agent
from steam_insights.config import settings
from steam_insights.corpus import read_jsonl
from steam_insights.llm import cost_usd, get_chat_model, model_name
from steam_insights.retrieval import load_retriever

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "eval" / "results"

JUDGE = """You grade an analytics assistant. Compare the ANSWER with the REFERENCE written by a human.
Key facts that a correct answer must contain: {facts}
Rules: numbers may be rounded (0.43 = 43%); extra correct detail is fine; a wrong number, a wrong
direction of change or a missing key fact lowers the grade.
Return only JSON: {{"verdict": "correct" | "partial" | "incorrect", "reason": "<one sentence>"}}

QUESTION: {question}
REFERENCE: {reference}
ANSWER: {answer}"""

SCORE = {"correct": 1.0, "partial": 0.5, "incorrect": 0.0}


def judge(llm, q: dict, answer: str) -> tuple[dict, int, int]:
    msg = llm.invoke(
        JUDGE.format(
            facts="; ".join(q.get("key_facts", [])),
            question=q["question"],
            reference=q["reference"],
            answer=answer or "(no answer)",
        )
    )
    raw = msg.content if isinstance(msg.content, str) else "".join(p.get("text", "") for p in msg.content)
    raw = raw.strip().removeprefix("```json").removeprefix("```").removesuffix("```")
    try:
        verdict = json.loads(raw)
    except ValueError:
        verdict = {"verdict": "incorrect", "reason": f"unparseable judge output: {raw[:80]}"}
    u = msg.usage_metadata or {}
    return verdict, u.get("input_tokens", 0), u.get("output_tokens", 0)


def main(provider: str) -> None:
    questions = read_jsonl(ROOT / "eval" / "qa.jsonl")
    agent = Agent(get_chat_model(provider), load_retriever())
    judge_llm = get_chat_model("gemini", settings.judge_model)
    RES.mkdir(parents=True, exist_ok=True)
    rows = []
    jin = jout = 0
    with (RES / f"qa_{provider}.jsonl").open("w", encoding="utf-8") as f:
        for i, q in enumerate(questions, 1):
            try:
                out = agent.ask(q["question"])
            except Exception as e:  # a crash counts as a wrong answer, not a skipped one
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
            verdict, a, b = judge(judge_llm, q, out["answer"])
            jin, jout = jin + a, jout + b
            row = {"id": q["id"], "type": q["type"], **out, "verdict": verdict}
            rows.append(row)
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            print(
                f"{i}/{len(questions)} {verdict.get('verdict')} {out.get('latency_s')}s",
                file=sys.stderr,
                flush=True,
            )

    lat = [r["latency_s"] for r in rows if r["latency_s"] is not None]
    cites = [c for r in rows for c in r["citations"]]
    by_type = {}
    for t in sorted({r["type"] for r in rows}):
        sub = [r for r in rows if r["type"] == t]
        by_type[t] = round(sum(SCORE.get(r["verdict"].get("verdict"), 0) for r in sub) / len(sub), 3)
    summary = {
        "provider": provider,
        "model": rows[0]["model"] if rows and "model" in rows[0] else model_name(agent.llm),
        "n": len(rows),
        "accuracy": round(sum(SCORE.get(r["verdict"].get("verdict"), 0) for r in rows) / len(rows), 3),
        "correct": sum(r["verdict"].get("verdict") == "correct" for r in rows),
        "partial": sum(r["verdict"].get("verdict") == "partial" for r in rows),
        "errors": sum("error" in r for r in rows),
        "accuracy_by_type": by_type,
        "citation_validity": round(sum(c["valid"] for c in cites) / len(cites), 3) if cites else None,
        "p50_latency_s": round(statistics.median(lat), 2) if lat else None,
        "p95_latency_s": round(sorted(lat)[int(0.95 * (len(lat) - 1))], 2) if lat else None,
        "agent_cost_usd": round(sum(r["cost_usd"] for r in rows), 4),
        "agent_cost_per_question_usd": round(sum(r["cost_usd"] for r in rows) / len(rows), 5),
        "judge_cost_usd": round(cost_usd(model_name(judge_llm), jin, jout), 4),
    }
    (RES / f"qa_{provider}_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main(sys.argv[1])
