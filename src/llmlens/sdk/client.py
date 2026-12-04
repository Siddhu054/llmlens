"""Thin client for apps: OpenAI-compatible calls through the gateway, with trace propagation."""
from __future__ import annotations

from typing import Any

import httpx
from pydantic import BaseModel

from llmlens.config import get_settings
from llmlens.sdk.tracing import trace_headers


class ChatResult(BaseModel):
    text: str
    model: str
    cache: str = "miss"
    cost_usd: float = 0.0
    trace_id: str = ""
    route_reason: str = ""
    input_tokens: int = 0
    output_tokens: int = 0


class GatewayClient:
    def __init__(self, api_key: str, base_url: str | None = None, http: httpx.AsyncClient | None = None):
        self.key, self.base = api_key, (base_url or get_settings().gateway_url).rstrip("/")
        self.http = http or httpx.AsyncClient(timeout=120)

    async def chat(self, messages: list[dict[str, Any]], *, model: str = "auto", temperature: float = 0.0,
                   prompt_id: str | None = None, prompt_version: str | None = None, session: str | None = None,
                   context_hash: str | None = None, kb_version: str | None = None, tags: list[str] | None = None,
                   no_cache: bool = False, **params: Any) -> ChatResult:
        h = {"authorization": f"Bearer {self.key}", **trace_headers()}
        for k, v in {"prompt-id": prompt_id, "prompt-version": prompt_version, "session": session,
                     "context-hash": context_hash, "kb-version": kb_version,
                     "tags": ",".join(tags or []) or None, "no-cache": "1" if no_cache else None}.items():
            if v:
                h["x-llmlens-" + k] = v
        r = await self.http.post(self.base + "/chat/completions", headers=h,
                                 json={"model": model, "messages": messages, "temperature": temperature, **params})
        r.raise_for_status()
        d, rh = r.json(), r.headers
        cost = rh.get("x-llmlens-cost-usd", "0")
        return ChatResult(
            text=d["choices"][0]["message"]["content"] or "", model=d["model"], cache=rh.get("x-llmlens-cache", "miss"),
            cost_usd=0.0 if cost == "unknown" else float(cost), trace_id=rh.get("x-llmlens-trace-id", ""),
            route_reason=rh.get("x-llmlens-route-reason", ""),
            input_tokens=d["usage"]["prompt_tokens"], output_tokens=d["usage"]["completion_tokens"])


def instrument_openai() -> None:
    """Make the official OpenAI client send W3C trace headers on every chat completion."""
    from openai.resources.chat import completions as c

    def patch(cls: Any) -> None:
        orig = cls.create
        if getattr(orig, "_llmlens", False):
            return

        def create(self: Any, *a: Any, **k: Any) -> Any:
            k["extra_headers"] = {**trace_headers(), **(k.get("extra_headers") or {})}
            return orig(self, *a, **k)

        create._llmlens = True  # type: ignore[attr-defined]
        cls.create = create

    patch(c.Completions)
    patch(c.AsyncCompletions)
