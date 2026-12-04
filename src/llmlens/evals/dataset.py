"""Eval datasets: one JSON object per line with at least ``id`` and ``input``."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any


def load_jsonl(path: str | Path) -> list[dict[str, Any]]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(ln) for ln in f if ln.strip()]


def load_dataset(path: str | Path) -> tuple[list[dict[str, Any]], str]:
    """Return examples and a content version."""
    ex = load_jsonl(path)
    ids = [e["id"] for e in ex]
    if len(set(ids)) != len(ids):
        raise ValueError("duplicate example ids")
    if any("input" not in e for e in ex):
        raise ValueError("every example needs an input")
    v = hashlib.sha256(json.dumps(ex, sort_keys=True).encode()).hexdigest()[:12]
    return ex, v
