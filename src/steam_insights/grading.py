"""Rule-based grading for questions whose reference is a number, a topic name or a date.

These 38 of the 58 questions need no LLM judge: the answer must contain the expected percentages
(within one point), the expected topic or the expected release dates.
"""

from __future__ import annotations

import re

PCT = re.compile(r"(\d+(?:\.\d+)?)\s*%")
FRACTION = re.compile(r"(?<![\d.])(0\.\d+)(?!\s*%)")
TOPIC_WORDS = {
    "bugs": r"\bbug",
    "balance": r"\bbalanc",
    "monetization": r"\bmonetiz",
    "performance": r"\bperformance\b",
    "content": r"\bcontent\b",
}


def percentages(text: str) -> list[float]:
    """Percent values mentioned in text, including fractions such as 0.75."""
    vals = [float(x) for x in PCT.findall(text)]
    vals += [100 * float(x) for x in FRACTION.findall(text)]
    return vals


def _has(vals: list[float], target: float, tol: float = 1.0) -> bool:
    return any(abs(v - target) <= tol for v in vals)


def grade(q: dict, answer: str) -> dict | None:
    """Return {"verdict", "reason"} for rule-gradable questions, None for qualitative ones."""
    exp = q.get("expected")
    if not exp:
        return None
    answer = answer or ""
    if q["type"] == "patch_change":
        vals = percentages(answer)
        hits = [_has(vals, exp["before_pct"]), _has(vals, exp["after_pct"])]
        verdict = "correct" if all(hits) else "partial" if any(hits) else "incorrect"
        return {"verdict": verdict, "reason": f"before/after found: {hits}"}
    if q["type"] == "complaint_topic":
        topic_ok = re.search(TOPIC_WORDS[exp["topic"]], answer, re.IGNORECASE) is not None
        share_ok = _has(percentages(answer), exp["share_pct"])
        verdict = "correct" if topic_ok and share_ok else "partial" if topic_ok else "incorrect"
        return {"verdict": verdict, "reason": f"topic {topic_ok}, share {share_ok}"}
    if q["type"] == "patch_list":
        found = [d in answer for d in exp["dates"]]
        verdict = "correct" if all(found) else "partial" if any(found) else "incorrect"
        return {"verdict": verdict, "reason": f"dates found: {sum(found)}/{len(found)}"}
    return None
