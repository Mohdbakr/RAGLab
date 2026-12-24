"""Centralized settings: the only place environment/config is read directly."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime configuration, from `AUDITBRAIN_<FIELD_NAME>` variables or a .env file."""

    model_config = SettingsConfigDict(env_prefix="AUDITBRAIN_", env_file=".env", extra="ignore")

    library: Path = Path("library")
    rules: Path = Path("label_rules.yaml")

    # "none" turns off search by meaning; exact-word search still works.
    embedding_model: str = "text-embedding-3-small"
    chat_model: str = "gpt-4o-mini"
    judge_model: str = "gpt-4o-mini"
    rerank_model: str = ""

    max_words: int = 380  # roughly 500 tokens
    min_words: int = 60
    overlap_words: int = 40

    candidates: int = 50
    top_k: int = 8


@lru_cache
def get_settings() -> Settings:
    """Return the process-wide Settings instance, built once and cached."""
    return Settings()
