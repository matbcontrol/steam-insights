from conftest import PATCH

from steam_insights.retrieval import rrf, tokenize


def test_tokenize_drops_stopwords():
    assert tokenize("The game is a BUGGY mess") == ["game", "buggy", "mess"]


def test_rrf_rewards_agreement():
    fused = rrf([["a", "b", "c"], ["b", "a", "d"]])
    assert fused[:2] in (["a", "b"], ["b", "a"])
    assert fused.index("d") > fused.index("a")


def test_bm25_finds_keyword(retriever):
    assert retriever.search("crashes swamp", mode="bm25", k=1)[0].id == "1"


def test_filters_apply_in_every_mode(retriever):
    for mode in ("dense", "bm25", "hybrid", "hybrid_rerank"):
        hits = retriever.search("game", mode=mode, k=10, appid=2767030)
        assert {h.id for h in hits} <= {"5", "6"}, mode
        hits = retriever.search("patch fps biome", mode=mode, k=10, appid=892970, start=PATCH)
        assert {h.id for h in hits} <= {"3", "4"}, mode


def test_rerank_reorders_pool(retriever):
    hits = retriever.search("battle pass prices skins", mode="hybrid_rerank", k=2)
    assert hits[0].id == "5"
