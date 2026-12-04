"""Settings (environment) and YAML config loading."""
from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT = Path(os.environ.get("LLMLENS_ROOT", Path(__file__).resolve().parents[2]))


class Settings(BaseSettings):
    """All values come from env vars / .env; provider keys are read by LiteLLM itself."""

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    database_url: str = "sqlite:///llmlens.db"
    redis_url: str = "memory://"
    mlflow_tracking_uri: str = "sqlite:///mlflow.db"
    model_strong: str = "mock/strong"
    model_cheap: str = "mock/cheap"
    model_judge: str = "mock/judge"
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    embedder: Literal["bge", "hash"] = "hash"
    semantic_cache_threshold: float = 0.92
    router_tau: float = 0.80
    router_model_path: str = "data/models/router.joblib"
    store_prompts: Literal["full", "redacted", "hash"] = "redacted"
    online_eval_sample_rate: float = 0.05
    online_eval_max_judge_calls_per_hour: int = 200
    platform_url: str = "http://localhost:8001"
    gateway_url: str = "http://localhost:8000/v1"
    admin_api_key: str = ""
    request_timeout_s: float = 60.0
    max_request_bytes: int = 1_000_000
    span_buffer_path: str = "spans-buffer.jsonl"


@lru_cache
def get_settings() -> Settings:
    return Settings()


@lru_cache
def load_yaml(name: str) -> dict[str, Any]:
    """Load ``config/<name>`` as a dict."""
    with open(ROOT / "config" / name, encoding="utf-8") as f:
        return yaml.safe_load(f) or {}
