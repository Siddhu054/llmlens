"""Cost calculation from dated, user-editable prices."""
from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

from llmlens.config import load_yaml
from llmlens.interfaces import Usage


class PriceBook:
    def __init__(self, data: dict[str, Any] | None = None):
        self.data = data if data is not None else load_yaml("pricing.yaml")
        self.as_of = self.data.get("as_of")

    def price(self, model: str, at: datetime | None = None) -> dict[str, float] | None:
        """The price entry in force at ``at`` (so old calls keep their old price)."""
        hist = self.data.get("models", {}).get(model)
        if not hist:
            return None
        day = (at or datetime.now(UTC)).date().isoformat()
        valid = [h for h in hist if str(h["effective_from"]) <= day]
        return max(valid, key=lambda h: str(h["effective_from"])) if valid else None

    def cost(self, model: str, usage: Usage, at: datetime | None = None) -> float | None:
        """USD cost, or None if the model has no configured price (never silently 0)."""
        p = self.price(model, at)
        if p is None:
            return None
        cached = min(usage.cached_tokens, usage.input_tokens)
        fresh = usage.input_tokens - cached
        return (
            fresh * p["input"] + cached * p.get("cached_input", p["input"]) + usage.output_tokens * p["output"]
        ) / 1e6
