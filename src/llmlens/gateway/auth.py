"""Per-app API keys (sha256 at rest) and app policies."""
from __future__ import annotations

import hashlib
import hmac
import os
from typing import Any

from pydantic import BaseModel, Field

from llmlens.config import load_yaml


class AppPolicy(BaseModel):
    app_id: str
    owner: str = ""
    key_hash: str = ""
    daily_budget_usd: float | None = None
    monthly_budget_usd: float | None = None
    rpm: float = 600
    models: list[str] = Field(default_factory=lambda: ["*"])
    on_hard_limit: str = "block"  # block | downgrade
    routing: str | None = None
    cache: dict[str, Any] = Field(default_factory=dict)


def hash_key(key: str) -> str:
    return hashlib.sha256(key.encode()).hexdigest()


class AppRegistry:
    def __init__(self, cfg: dict[str, Any] | None = None):
        cfg = cfg if cfg is not None else load_yaml("apps.yaml")
        self.apps: dict[str, AppPolicy] = {}
        for app_id, raw in cfg.get("apps", {}).items():
            a = dict(raw)
            key = os.environ.get("LLMLENS_KEY_" + app_id.upper().replace("-", "_")) or a.get("key", "")
            a.pop("key", None)
            a.setdefault("key_hash", hash_key(str(key)) if key else "")
            self.apps[app_id] = AppPolicy(app_id=app_id, **a)

    def authenticate(self, bearer: str | None) -> AppPolicy | None:
        if not bearer:
            return None
        h = hash_key(bearer.removeprefix("Bearer ").strip())
        for a in self.apps.values():
            if a.key_hash and hmac.compare_digest(a.key_hash, h):
                return a
        return None
