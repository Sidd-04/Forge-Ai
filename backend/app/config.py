from __future__ import annotations

from pathlib import Path
from typing import Optional
from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT_DIR = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=str(ROOT_DIR / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    forgeai_llm_provider: str = "groq"
    forgeai_fallback_provider: str = "gemini"

    groq_api_key: str = ""
    groq_model: str = "llama-3.1-8b-instant"
    groq_base_url: str = "https://api.groq.com/openai/v1"

    gemini_api_key: str = ""
    gemini_model: str = "gemini-3.8-flash"
    gemini_base_url: str = "https://generativelanguage.googleapis.com/v1beta/openai"

    openai_api_key: str = ""
    openai_base_url: str = "https://api.openai.com/v1"
    forgeai_model: str = "gpt-4o-mini"

    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "llama3.1:8b"

    forgeai_embedding_model: str = "all-MiniLM-L6-v2"
    forgeai_embedding_provider: str = "sentence-transformers"

    forgeai_default_top_k: int = 5
    forgeai_default_similarity_threshold: float = 0.25

    forgeai_max_optimization_iterations: int = 3
    forgeai_pass_threshold: float = 0.80
    forgeai_llm_timeout: int = 60

    forgeai_db_path: str = "artifacts/forgeai.db"
    forgeai_artifacts_dir: str = "artifacts/runs"
    forgeai_uploads_dir: str = "artifacts/uploads"
    forgeai_max_upload_mb: int = 25

    forgeai_host: str = "0.0.0.0"
    forgeai_port: int = 8000
    forgeai_cors_origins: str = "*"

    @property
    def db_path(self) -> Path:
        p = Path(self.forgeai_db_path)
        return p if p.is_absolute() else ROOT_DIR / p

    @property
    def artifacts_dir(self) -> Path:
        p = Path(self.forgeai_artifacts_dir)
        return p if p.is_absolute() else ROOT_DIR / p

    @property
    def uploads_dir(self) -> Path:
        p = Path(self.forgeai_uploads_dir)
        return p if p.is_absolute() else ROOT_DIR / p

    @property
    def cors_origins_list(self) -> list[str]:
        return [o.strip() for o in self.forgeai_cors_origins.split(",") if o.strip()]


_settings: Optional[Settings] = None


def get_settings() -> Settings:
    global _settings
    if _settings is None:
        _settings = Settings()
        _settings.db_path.parent.mkdir(parents=True, exist_ok=True)
        _settings.artifacts_dir.mkdir(parents=True, exist_ok=True)
        _settings.uploads_dir.mkdir(parents=True, exist_ok=True)
    return _settings


def reload_settings() -> Settings:
    global _settings
    _settings = None
    return get_settings()
