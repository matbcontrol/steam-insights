"""Agent graph and API with a scripted chat model: checks tool routing and citation validation."""

from fastapi.testclient import TestClient
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage

from steam_insights import api
from steam_insights.agent import Agent


class ScriptedModel(GenericFakeChatModel):
    def bind_tools(self, tools, **kwargs):
        return self


def scripted_agent(retriever):
    msgs = iter(
        [
            AIMessage(
                "",
                tool_calls=[
                    {"name": "search_reviews", "args": {"query": "crashes", "game": "Valheim"}, "id": "c1"}
                ],
            ),
            AIMessage("Players report crashes in the swamp [r:1]. Unverified claim [r:999]."),
        ]
    )
    return Agent(ScriptedModel(messages=msgs), retriever)


def test_agent_calls_tool_and_validates_citations(retriever):
    out = scripted_agent(retriever).ask("What bugs do Valheim players report?")
    assert out["tool_calls"] == ["search_reviews"]
    cites = {c["id"]: c["valid"] for c in out["citations"]}
    assert cites == {"1": True, "999": False}
    assert out["cost_usd"] == 0


def test_api_endpoints(retriever, monkeypatch):
    monkeypatch.setattr(api, "get_retriever", lambda: retriever)
    monkeypatch.setattr(api, "get_agent", lambda provider: scripted_agent(retriever))
    client = TestClient(api.app)
    assert client.get("/health").json()["reviews"] == 6
    assert client.get("/patches", params={"game": "valheim"}).json()[0]["patch_id"] == "p1"
    hits = client.post("/search", json={"query": "battle pass prices", "k": 1}).json()
    assert hits[0]["id"] == "5"
    assert client.post("/search", json={"query": "x y", "mode": "bad"}).status_code == 422
    assert client.post("/search", json={"query": "x y", "game": "Half-Life 3"}).status_code == 404
    ans = client.post("/ask", json={"question": "What bugs?"}).json()
    assert ans["citations"][0]["valid"] is True
