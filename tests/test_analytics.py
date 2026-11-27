from steam_insights import analytics, corpus


def test_tag_topics():
    assert analytics.tag_topics("constant crashes and fps drops") == ["bugs", "performance"]
    assert analytics.tag_topics("battle pass is a cash grab") == ["monetization"]
    assert analytics.tag_topics("love it") == []


def test_compare_patch_uses_steam_summary_and_sample():
    res = analytics.compare_patch("p1")
    assert res["before"]["steam_positive_share"] == 0.6
    assert res["after"]["steam_positive_share"] == 0.3
    assert res["before"]["sample"]["reviews"] == 2
    assert res["after"]["sample"]["complaint_topic_share"]["performance"] == 1.0


def test_compare_unknown_patch():
    assert "error" in analytics.compare_patch("nope")


def test_game_id_by_name_and_id():
    assert corpus.game_id("valheim") == 892970
    assert corpus.game_id("892970") == 892970
    assert corpus.game_id("Half-Life 3") is None
