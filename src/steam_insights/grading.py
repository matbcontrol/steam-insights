"""Rule-based grading for questions whose reference is a number, a topic name or a date.

These 38 of the 58 questions need no LLM judge: the answer must contain the expected percentages
(within one point), the expected topic or the expected release dates.
"""

from __future__ import annotations

import re
from datetime import datetime

PCT = re.compile(r"(\d+(?:\.\d+)?)\s*%")
FRACTION = re.compile(r"(?<![\d.])(0\.\d+)(?!\s*%)")
TOPIC_WORDS = {
    "bugs": r"\bbug",
    "balance": r"\bbalanc",
    "monetization": r"\bmonetiz",
    "performance": r"\bperformance\b",
    "content": r"\bcontent\b",
}


MONTH = r"(January|February|March|April|May|June|July|August|September|October|November|December)"
DATE_MDY = re.compile(MONTH + r"\s+(\d{1,2}),?\s+(\d{4})", re.IGNORECASE)
DATE_DMY = re.compile(r"(\d{1,2})\s+" + MONTH + r",?\s+(\d{4})", re.IGNORECASE)


def iso_dates(text: str) -> set[str]:
    """Dates in text as YYYY-MM-DD, whether written 2026-07-08, July 8, 2026 or 8 July 2026."""
    out = set(re.findall(r"\d{4}-\d{2}-\d{2}", text))
    for m, d, y in DATE_MDY.findall(text):
        out.add(datetime.strptime(f"{m} {d} {y}", "%B %d %Y").strftime("%Y-%m-%d"))
    for d, m, y in DATE_DMY.findall(text):
        out.add(datetime.strptime(f"{m} {d} {y}", "%B %d %Y").strftime("%Y-%m-%d"))
    return out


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
        # the expected share must sit next to the topic name, so listing every topic does not pass
        share_ok = any(
            _has(percentages(m.group(0)), exp["share_pct"])
            and re.search(
                TOPIC_WORDS[exp["topic"]], answer[max(0, m.start() - 60) : m.end() + 25], re.IGNORECASE
            )
            for m in PCT.finditer(answer)
        ) or any(
            _has([100 * float(m.group(1))], exp["share_pct"])
            and re.search(
                TOPIC_WORDS[exp["topic"]], answer[max(0, m.start() - 60) : m.end() + 25], re.IGNORECASE
            )
            for m in FRACTION.finditer(answer)
        )
        verdict = "correct" if topic_ok and share_ok else "partial" if topic_ok else "incorrect"
        return {"verdict": verdict, "reason": f"topic {topic_ok}, share {share_ok}"}
    if q["type"] == "patch_list":
        dates = iso_dates(answer)
        found = [d in dates for d in exp["dates"]]
        verdict = "correct" if all(found) else "partial" if any(found) else "incorrect"
        return {"verdict": verdict, "reason": f"dates found: {sum(found)}/{len(found)}"}
    return None
