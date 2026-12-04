"""Cascade: cheap first, escalate when a confidence check fails."""
from __future__ import annotations

import json
from typing import Any

from llmlens.interfaces import LLMRequest, LLMResponse, RouteDecision


def strip_fence(text: str) -> str:
    t = text.strip()
    if t.startswith("```"):
        t = t.split("\n", 1)[-1].rsplit("```", 1)[0]
    return t.strip()


class CascadeRouter:
    def __init__(self, strong: str, cheap: str, cfg: dict[str, Any] | None = None):
        self.strong, self.cheap, self.cfg = strong, cheap, cfg or {}

    def route(self, req: LLMRequest, allowed: list[str]) -> RouteDecision:
        return RouteDecision(model=self.cheap, reason="cascade:cheap-first", cascade=True)

    def escalate_reason(self, req: LLMRequest, resp: LLMResponse) -> str | None:
        """Why the cheap answer is not trusted, or None if it is accepted."""
        if not resp.text.strip() and not resp.tool_calls:
            return "empty"
        if req.response_format:
            try:
                obj = json.loads(strip_fence(resp.text))
                if schema := (req.response_format.get("json_schema") or {}).get("schema"):
                    import jsonschema

                    jsonschema.validate(obj, schema)
            except Exception:
                return "schema"
        low = resp.text.lower()
        if any(p in low for p in self.cfg.get("uncertain_phrases", [])):
            return "self-reported-uncertainty"
        thr = self.cfg.get("min_avg_logprob")
        if thr is not None and resp.avg_logprob is not None and resp.avg_logprob < thr:
            return "low-logprob"
        return None
