"""LangGraph tool-calling agent over the review corpus.

Graph: agent -> (tool calls?) -> tools -> agent ... -> END.
The answer must cite reviews as [r:<id>]; citations are checked against ids the tools returned.
"""

from __future__ import annotations

import json
import re
import time
from datetime import UTC, datetime
from typing import Annotated, TypedDict

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import tool
from langgraph.graph import END, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode

from steam_insights import analytics, corpus
from steam_insights.config import GAMES
from steam_insights.llm import cost_usd, langfuse_callbacks, model_name, usage_from_messages

CITE = re.compile(r"\[r:(\d+)\]")
MAX_STEPS = 8

SYSTEM = f"""You are a game analytics assistant. You answer questions about player reviews on Steam
for these games: {", ".join(m["name"] for m in GAMES.values())}.
Use the tools. Never invent numbers: every number must come from a tool result.
For questions about why players feel something or what they say, call search_reviews and quote reviews.
For changes around a patch, call compare_patch; steam_positive_share covers all reviews in the window.
When you quote or paraphrase a review, cite it as [r:<review id>] using ids returned by search_reviews.
Dates are UTC. Be concise: at most 6 sentences."""


def _date(ts: int) -> str:
    return datetime.fromtimestamp(ts, tz=UTC).strftime("%Y-%m-%d")


def _ts(date: str | None) -> int | None:
    if not date:
        return None
    return int(datetime.strptime(date, "%Y-%m-%d").replace(tzinfo=UTC).timestamp())


def build_tools(retriever):
    @tool
    def search_reviews(
        query: str,
        game: str | None = None,
        sentiment: str | None = None,
        start_date: str | None = None,
        end_date: str | None = None,
        k: int = 5,
    ) -> str:
        """Search player reviews. game: name; sentiment: 'positive' or 'negative';
        dates as YYYY-MM-DD. Returns review ids, dates, verdicts and text snippets."""
        flt = {
            "appid": corpus.game_id(game) if game else None,
            "voted_up": {"positive": True, "negative": False}.get((sentiment or "").lower()),
            "start": _ts(start_date),
            "end": _ts(end_date),
        }
        hits = retriever.search(query, k=min(int(k), 10), **flt)
        return json.dumps(
            [
                {
                    "id": h.id,
                    "game": GAMES[h.review["appid"]]["name"],
                    "date": _date(h.review["created"]),
                    "recommended": h.review["voted_up"],
                    "text": h.review["text"][:400],
                }
                for h in hits
            ],
            ensure_ascii=False,
        )

    @tool
    def list_patches(game: str | None = None) -> str:
        """List the major patches covered by the dataset, with patch_id and date."""
        appid = corpus.game_id(game) if game else None
        rows = analytics.list_patches(appid)
        return json.dumps([{**r, "date": _date(r["date"])} for r in rows], ensure_ascii=False)

    @tool
    def compare_patch(game: str, patch: str) -> str:
        """Compare the 7 days before and after a patch: share of positive reviews and complaint topics.
        patch: version or title fragment (e.g. '7.2.0', 'Season 10'), release date YYYY-MM-DD or patch_id."""
        appid = corpus.game_id(game)
        found = analytics.find_patch(patch, appid)
        if found is None:
            known = [{"title": p["title"], "date": _date(p["date"])} for p in analytics.list_patches(appid)]
            return json.dumps(
                {"error": f"no patch matching {patch!r}", "known_patches": known}, ensure_ascii=False
            )
        res = analytics.compare_patch(found["patch_id"])
        if "date" in res:
            res["date"] = _date(res["date"])
        return json.dumps(res, ensure_ascii=False)

    @tool
    def complaint_topics(game: str, start_date: str | None = None, end_date: str | None = None) -> str:
        """Share of negative reviews mentioning bugs, balance, monetization, performance, content."""
        appid = corpus.game_id(game)
        if appid is None:
            return json.dumps({"error": f"unknown game {game}"})
        return json.dumps(analytics.topic_shares(appid, _ts(start_date), _ts(end_date)))

    return [search_reviews, list_patches, compare_patch, complaint_topics]


class State(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]
    steps: int


def build_graph(llm, tools):
    bound = llm.bind_tools(tools)

    def agent(state: State):
        msg = bound.invoke([SystemMessage(SYSTEM), *state["messages"]])
        return {"messages": [msg], "steps": state.get("steps", 0) + 1}

    def route(state: State):
        last = state["messages"][-1]
        if isinstance(last, AIMessage) and last.tool_calls and state["steps"] < MAX_STEPS:
            return "tools"
        return END

    g = StateGraph(State)
    g.add_node("agent", agent)
    g.add_node("tools", ToolNode(tools))
    g.set_entry_point("agent")
    g.add_conditional_edges("agent", route, {"tools": "tools", END: END})
    g.add_edge("tools", "agent")
    return g.compile()


def _text(content) -> str:
    if isinstance(content, str):
        return content
    return "".join(p.get("text", "") if isinstance(p, dict) else str(p) for p in content)


class Agent:
    def __init__(self, llm, retriever):
        self.llm = llm
        self.tools = build_tools(retriever)
        self.graph = build_graph(llm, self.tools)

    def ask(self, question: str) -> dict:
        t0 = time.perf_counter()
        state = self.graph.invoke(
            {"messages": [HumanMessage(question)], "steps": 0},
            config={"callbacks": langfuse_callbacks(), "recursion_limit": 2 * MAX_STEPS + 2},
        )
        latency = time.perf_counter() - t0
        msgs = state["messages"]
        answer = _text(msgs[-1].content) if isinstance(msgs[-1], AIMessage) else ""
        returned: set[str] = set()
        tool_calls = []
        for m in msgs:
            if isinstance(m, ToolMessage):
                tool_calls.append(m.name)
                if m.name == "search_reviews":
                    try:
                        returned |= {r["id"] for r in json.loads(m.content)}
                    except (ValueError, TypeError, KeyError):
                        pass
        cited = CITE.findall(answer)
        tin, tout = usage_from_messages(msgs)
        name = model_name(self.llm)
        by_id = {r["id"]: r for r in corpus.reviews()}
        return {
            "answer": answer,
            "citations": [
                {"id": c, "url": by_id[c]["url"] if c in by_id else None, "valid": c in returned}
                for c in dict.fromkeys(cited)
            ],
            "tool_calls": tool_calls,
            "model": name,
            "latency_s": round(latency, 2),
            "input_tokens": tin,
            "output_tokens": tout,
            "cost_usd": round(cost_usd(name, tin, tout), 6),
        }
