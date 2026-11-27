"""FastAPI service: /search (retrieval only), /ask (agent), /patches, /health."""

from __future__ import annotations

from functools import lru_cache

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from steam_insights import analytics, corpus

app = FastAPI(title="steam-insights", version="0.1.0")


class SearchRequest(BaseModel):
    query: str = Field(min_length=2)
    game: str | None = None
    k: int = Field(5, ge=1, le=20)
    mode: str = "hybrid_rerank"


class AskRequest(BaseModel):
    question: str = Field(min_length=3)
    provider: str | None = None  # ollama | gemini


@lru_cache
def get_retriever():
    from steam_insights.retrieval import load_retriever

    return load_retriever()


@lru_cache
def get_agent(provider: str | None):
    from steam_insights.agent import Agent
    from steam_insights.llm import get_chat_model

    return Agent(get_chat_model(provider), get_retriever())


@app.get("/health")
def health():
    return {"status": "ok", "reviews": len(corpus.reviews()), "patches": len(corpus.patches())}


@app.get("/patches")
def patches(game: str | None = None):
    return analytics.list_patches(corpus.game_id(game) if game else None)


@app.post("/search")
def search(req: SearchRequest):
    if req.mode not in {"dense", "bm25", "hybrid", "hybrid_rerank"}:
        raise HTTPException(422, "mode must be dense, bm25, hybrid or hybrid_rerank")
    appid = corpus.game_id(req.game) if req.game else None
    if req.game and appid is None:
        raise HTTPException(404, f"unknown game {req.game}")
    hits = get_retriever().search(req.query, k=req.k, mode=req.mode, appid=appid)
    return [{"id": h.id, "score": h.score, "url": h.review["url"], "text": h.review["text"]} for h in hits]


@app.post("/ask")
def ask(req: AskRequest):
    if req.provider not in {None, "ollama", "gemini"}:
        raise HTTPException(422, "provider must be ollama or gemini")
    return get_agent(req.provider).ask(req.question)
