"""Rules router (first matching rule wins) and constant router."""
from __future__ import annotations

from typing import Any

from llmlens.gateway.tokens import count_messages
from llmlens.interfaces import LLMRequest, RouteDecision


class FixedRouter:
    def __init__(self, model: str, reason: str = "fixed"):
        self.model, self.reason = model, reason

    def route(self, req: LLMRequest, allowed: list[str]) -> RouteDecision:
        return RouteDecision(model=self.model, reason=self.reason)


class RulesRouter:
    def __init__(self, cfg: dict[str, Any], strong: str, cheap: str):
        self.cfg, self.models = cfg, {"strong": strong, "cheap": cheap}

    @staticmethod
    def _match(r: dict[str, Any], req: LLMRequest, n: int) -> bool:
        caps = ({"json"} if req.response_format else set()) | ({"tools"} if req.tools else set())
        return (
            ("app" not in r or r["app"] == req.meta.app_id)
            and ("tag" not in r or r["tag"] in req.meta.tags)
            and ("capability" not in r or r["capability"] in caps)
            and ("min_tokens" not in r or n >= r["min_tokens"])
            and ("max_tokens" not in r or n <= r["max_tokens"]))

    def route(self, req: LLMRequest, allowed: list[str]) -> RouteDecision:
        n = count_messages(req.messages)
        for r in self.cfg.get("rules", []):
            if self._match(r, req, n):
                return RouteDecision(model=self.models[r["use"]], reason=f"rule:{r['name']}")
        return RouteDecision(model=self.models[self.cfg.get("default", "strong")], reason="rule:default")
