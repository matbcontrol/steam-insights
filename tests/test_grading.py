from steam_insights.grading import grade, percentages


def test_percentages_reads_percent_and_fractions():
    assert percentages("fell from 75% to 0.17") == [75.0, 17.0]
    assert percentages("6037 reviews, 1.0 release") == []


def test_patch_change():
    q = {"type": "patch_change", "expected": {"before_pct": 75, "after_pct": 17}}
    assert grade(q, "It fell from 75.4% to 16.8%.")["verdict"] == "correct"
    assert grade(q, "Before it was 75%.")["verdict"] == "partial"
    assert grade(q, "It went down a lot.")["verdict"] == "incorrect"


def test_complaint_topic():
    q = {"type": "complaint_topic", "expected": {"topic": "bugs", "share_pct": 32}}
    assert grade(q, "Bugs, in 32% of negative reviews.")["verdict"] == "correct"
    assert grade(q, "Mostly bug reports.")["verdict"] == "partial"
    assert grade(q, "Balance, 32%.")["verdict"] == "incorrect"


def test_patch_list_and_qualitative():
    q = {"type": "patch_list", "expected": {"dates": ["2026-07-08", "2026-11-12"]}}
    assert grade(q, "On 2026-07-08 and 2026-11-12.")["verdict"] == "correct"
    assert grade(q, "On 2026-07-08.")["verdict"] == "partial"
    assert grade({"type": "qualitative"}, "anything") is None
