from functools import lru_cache
from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    google_api_key: str = ""
    host: str = "127.0.0.1"
    port: int = 8000
    model_name: str = "gemini-3.5-flash-lite"
    temperature: float = 0.7
    max_tokens: int = 4096
    # Gemini 3 models cannot switch thinking off (thinking_budget=0 is rejected); "minimal" is the lowest level
    thinking_level: str = "minimal"
    session_timeout_seconds: int = 600

    # RAG
    embedding_model: str = "models/gemini-embedding-001"
    data_dir: Path = Path(__file__).resolve().parents[2] / "data"
    chunk_size: int = 1000
    chunk_overlap: int = 150
    top_k: int = 4
    candidate_k: int = 10  # fetched by each search, before ranking
    history_turns: int = 6  # user turns sent to the model
    max_rewrites: int = 2
    max_upload_mb: int = 10

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")


@lru_cache
def get_settings() -> Settings:
    return Settings()