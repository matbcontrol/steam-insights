from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=ROOT / ".env", extra="ignore")

    data_dir: Path = ROOT / "data"
    models_dir: Path = ROOT / "data" / "models"
    qdrant_path: Path = ROOT / "data" / "qdrant"
    qdrant_url: str | None = None  # set in docker-compose to use the Qdrant server
    collection: str = "reviews"

    embed_model: str = "BAAI/bge-small-en-v1.5"
    # ms-marco-MiniLM beat bge-reranker-base on our eval (MRR 0.83 vs 0.67) and is 5x faster on CPU
    rerank_model: str = "Xenova/ms-marco-MiniLM-L-6-v2"

    llm_provider: str = "ollama"  # ollama | gemini
    ollama_model: str = "qwen2.5:3b"
    ollama_base_url: str = "http://localhost:11434"
    gemini_model: str = "gemini-3.5-flash-lite"  # agent under test
    # judge: not the model under test; the free tier allows gemini-3.6-flash only 20 calls a day
    judge_model: str = "gemini-3.1-flash-lite"
    google_api_key: str | None = None

    langfuse_public_key: str | None = None
    langfuse_secret_key: str | None = None
    langfuse_host: str = "https://cloud.langfuse.com"

    steam_delay_s: float = 1.5
    steam_window_pages: int = 8  # 100 reviews per page


settings = Settings()

# 8 games, two genres. Free-to-play live service and paid co-op survival.
GAMES: dict[int, dict] = {
    2767030: {"name": "Marvel Rivals", "genre": "f2p_live_service"},
    2074920: {"name": "The First Descendant", "genre": "f2p_live_service"},
    2139460: {"name": "Once Human", "genre": "f2p_live_service"},
    2073850: {"name": "THE FINALS", "genre": "f2p_live_service"},
    553850: {"name": "HELLDIVERS 2", "genre": "coop_survival"},
    1623730: {"name": "Palworld", "genre": "coop_survival"},
    1966720: {"name": "Lethal Company", "genre": "coop_survival"},
    892970: {"name": "Valheim", "genre": "coop_survival"},
}

TOPICS = ["bugs", "balance", "monetization", "performance", "content"]
