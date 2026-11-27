"""Chat model factory, token cost accounting and optional Langfuse tracing."""

from __future__ import annotations

import os

from steam_insights.config import settings

# USD per 1M tokens (input, output). Local models cost 0 in API money; their cost is CPU time,
# which is reported as latency. Update cloud prices from the provider's pricing page before a run.
PRICES = {
    "gemini-3.6-flash": (0.75, 3.75),
    "gemini-3.5-flash-lite": (0.30, 2.50),
    "gemini-3.1-flash-lite": (0.25, 1.50),
}


def get_chat_model(provider: str | None = None, model: str | None = None):
    provider = provider or settings.llm_provider
    if provider == "ollama":
        from langchain_ollama import ChatOllama

        return ChatOllama(
            model=model or settings.ollama_model,
            base_url=settings.ollama_base_url,
            temperature=0,
            num_ctx=8192,
        )
    if provider == "gemini":
        from langchain_google_genai import ChatGoogleGenerativeAI

        if not settings.google_api_key:
            raise RuntimeError("GOOGLE_API_KEY is not set in .env")
        return ChatGoogleGenerativeAI(
            model=model or settings.gemini_model, temperature=0, google_api_key=settings.google_api_key
        )
    raise ValueError(f"unknown provider {provider}")


def model_name(llm) -> str:
    return getattr(llm, "model", None) or getattr(llm, "model_name", "unknown")


def cost_usd(model: str, input_tokens: int, output_tokens: int) -> float:
    pin, pout = PRICES.get(model.removeprefix("models/"), (0.0, 0.0))
    return (input_tokens * pin + output_tokens * pout) / 1e6


def usage_from_messages(messages) -> tuple[int, int]:
    tin = tout = 0
    for m in messages:
        u = getattr(m, "usage_metadata", None) or {}
        tin += u.get("input_tokens", 0)
        tout += u.get("output_tokens", 0)
    return tin, tout


def langfuse_callbacks() -> list:
    """Langfuse callback handler when keys are configured, otherwise nothing."""
    if not (settings.langfuse_public_key and settings.langfuse_secret_key):
        return []
    os.environ.setdefault("LANGFUSE_PUBLIC_KEY", settings.langfuse_public_key)
    os.environ.setdefault("LANGFUSE_SECRET_KEY", settings.langfuse_secret_key)
    os.environ.setdefault("LANGFUSE_HOST", settings.langfuse_host)
    from langfuse.langchain import CallbackHandler

    return [CallbackHandler()]
