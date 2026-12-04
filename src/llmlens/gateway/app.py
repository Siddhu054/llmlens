"""OpenAI-compatible HTTP gateway."""
from __future__ import annotations

import json
import logging
import time
import uuid
from collections.abc import AsyncIterator
from typing import Any

from fastapi import FastAPI, Header, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from llmlens.config import ROOT, Settings, get_settings, load_yaml
from llmlens.embeddings import get_embedder
from llmlens.gateway.auth import AppRegistry
from llmlens.gateway.budgets import BudgetManager
from llmlens.gateway.cache.exact import ExactCache
from llmlens.gateway.cache.policy import CachePolicy
from llmlens.gateway.cache.semantic import SemanticCache
from llmlens.gateway.kv import make_stores
from llmlens.gateway.pipeline import GatewayResult, LimitError, Pipeline
from llmlens.gateway.pricing import PriceBook
from llmlens.gateway.providers import MultiProvider, ResilientProvider
from llmlens.gateway.router.cascade import CascadeRouter
from llmlens.gateway.router.learned import LearnedRouter
from llmlens.gateway.router.rules import FixedRouter, RulesRouter
from llmlens.interfaces import LLMProvider, LLMRequest, ProviderError, RequestMeta, Router

log = logging.getLogger("llmlens.gateway")


class ChatBody(BaseModel):
    """Subset of the OpenAI chat-completions body that the gateway understands; extras are ignored."""

    model_config = ConfigDict(extra="ignore")
    model: str = "auto"
    messages: list[dict[str, Any]] = Field(min_length=1)
    temperature: float | None = None
    max_tokens: int | None = Field(None, ge=1)
    max_completion_tokens: int | None = Field(None, ge=1)
    stop: str | list[str] | None = None
    seed: int | None = None
    stream: bool = False
    stream_options: dict[str, Any] | None = None
    response_format: dict[str, Any] | None = None
    tools: list[dict[str, Any]] | None = None
    tool_choice: Any | None = None
    user: str | None = None


def build_router(s: Settings, mode: str | None = None) -> Router:
    cfg = load_yaml("routing.yaml")
    mode = mode or cfg.get("mode", "rules")
    if mode in ("strong", "cheap"):
        return FixedRouter(getattr(s, f"model_{mode}"), f"fixed:{mode}")
    if mode == "cascade":
        return CascadeRouter(s.model_strong, s.model_cheap, cfg.get("cascade"))
    path = ROOT / s.router_model_path
    if mode == "learned" and path.exists():
        return LearnedRouter.load(path, get_embedder(), s.model_strong, s.model_cheap, s.router_tau)
    if mode == "learned":
        log.warning("no trained router at %s; using rules", path)
    return RulesRouter(cfg, s.model_strong, s.model_cheap)


def build_pipeline(s: Settings | None = None, provider: LLMProvider | None = None) -> Pipeline:
    s = s or get_settings()
    cc, lim, rc = load_yaml("cache.yaml"), load_yaml("apps.yaml").get("limits", {}), load_yaml("routing.yaml")
    emb = get_embedder()
    kv, index = make_stores(s.redis_url, 384)
    policy = CachePolicy(cc["policy"])
    return Pipeline(
        ResilientProvider(provider or MultiProvider(), rc.get("fallbacks"), timeout_s=s.request_timeout_s),
        build_router(s), PriceBook(), strong=s.model_strong, cheap=s.model_cheap,
        exact=ExactCache(kv, cc["exact"]["ttl_s"], policy.by_user) if cc["exact"]["enabled"] else None,
        semantic=SemanticCache(index, emb, s.semantic_cache_threshold, cc["semantic"]["ttl_s"], policy.by_user)
        if cc["semantic"]["enabled"] else None,
        policy=policy, budgets=BudgetManager(kv, lim.get("soft_budget_ratio", 0.8)),
        max_output_tokens=lim.get("max_output_tokens", 2048))


def _err(status: int, kind: str, msg: str = "") -> JSONResponse:
    return JSONResponse({"error": {"message": msg or kind, "type": kind, "code": kind}}, status_code=status)


STATUS = {"rate_limit_exceeded": 429, "budget_exceeded": 402, "model_not_allowed": 403,
          "rate_limit": 429, "timeout": 504, "bad_request": 400, "circuit_open": 503, "server_error": 502}


def _headers(r: GatewayResult) -> dict[str, str]:
    h = {"x-llmlens-cache": r.cache, "x-llmlens-model": r.response.model, "x-llmlens-route-reason": r.route_reason,
         "x-llmlens-trace-id": r.trace_id, "x-llmlens-budget": r.budget_state}
    h["x-llmlens-cost-usd"] = "unknown" if r.cost_usd is None else f"{0.0 if r.cache != 'miss' else r.cost_usd:.8f}"
    return h


def _usage(r: GatewayResult) -> dict[str, Any]:
    u = r.response.usage
    return {"prompt_tokens": u.input_tokens, "completion_tokens": u.output_tokens,
            "total_tokens": u.input_tokens + u.output_tokens,
            "prompt_tokens_details": {"cached_tokens": u.cached_tokens}}


def create_app(pipeline: Pipeline | None = None, registry: AppRegistry | None = None) -> FastAPI:
    s = get_settings()
    app = FastAPI(title="LLMLens gateway")
    app.state.pipeline = pipeline or build_pipeline(s)
    app.state.registry = registry or AppRegistry()

    @app.get("/health")
    async def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/metrics")
    async def metrics() -> Response:
        from prometheus_client import CONTENT_TYPE_LATEST, generate_latest

        return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)

    @app.get("/v1/models", response_model=None)
    async def models(authorization: str | None = Header(None)) -> Any:
        pol = app.state.registry.authenticate(authorization)
        if not pol:
            return _err(401, "invalid_api_key")
        names = ["auto", *PriceBook().data["models"]]
        if "*" not in pol.models:
            names = [n for n in names if n == "auto" or n in pol.models]
        return {"object": "list", "data": [{"id": n, "object": "model", "created": 0, "owned_by": "llmlens"} for n in names]}

    @app.post("/v1/chat/completions", response_model=None)
    async def chat(request: Request) -> Any:
        pol = app.state.registry.authenticate(request.headers.get("authorization"))
        if not pol:
            return _err(401, "invalid_api_key")
        raw = bytearray()
        async for chunk in request.stream():  # enforce the limit while reading, not after
            raw += chunk
            if len(raw) > s.max_request_bytes:
                return _err(413, "request_too_large")
        try:
            body = ChatBody.model_validate_json(bytes(raw))
        except ValidationError as e:
            return _err(400, "invalid_request_error", str(e.errors(include_url=False, include_input=False))[:500])
        h = request.headers
        meta = RequestMeta(
            app_id=pol.app_id, user_id=body.user, prompt_id=h.get("x-llmlens-prompt-id"),
            prompt_version=h.get("x-llmlens-prompt-version"), session_id=h.get("x-llmlens-session"),
            tags=[t.strip() for t in h.get("x-llmlens-tags", "").split(",") if t.strip()],
            no_cache=h.get("x-llmlens-no-cache", "").lower() in ("1", "true", "yes"),
            context_hash=h.get("x-llmlens-context-hash", ""), kb_version=h.get("x-llmlens-kb-version", ""),
            traceparent=h.get("traceparent"))
        req = LLMRequest(
            model=body.model, messages=body.messages,
            # OpenAI's default temperature is 1; keep it so that caching is opt-in through low temperature.
            temperature=1.0 if body.temperature is None else body.temperature,
            max_tokens=body.max_tokens or body.max_completion_tokens,
            stop=[body.stop] if isinstance(body.stop, str) else body.stop, seed=body.seed,
            response_format=body.response_format if (body.response_format or {}).get("type") != "text" else None,
            tools=body.tools, tool_choice=body.tool_choice, meta=meta)
        pl: Pipeline = app.state.pipeline
        rid = "chatcmpl-" + uuid.uuid4().hex[:24]
        try:
            if body.stream:
                return await _stream(pl, req, pol, rid, bool((body.stream_options or {}).get("include_usage")))
            r = await pl.handle(req, pol)
        except (LimitError, ProviderError) as e:
            return _err(STATUS.get(e.kind, 502), e.kind, str(e))
        msg: dict[str, Any] = {"role": "assistant", "content": r.response.text}
        if r.response.tool_calls:
            msg["tool_calls"] = r.response.tool_calls
        return JSONResponse({
            "id": rid, "object": "chat.completion", "created": int(time.time()), "model": r.response.model,
            "choices": [{"index": 0, "message": msg, "finish_reason": r.response.finish_reason, "logprobs": None}],
            "usage": _usage(r)}, headers=_headers(r))

    async def _stream(pl: Pipeline, req: LLMRequest, pol: Any, rid: str, want_usage: bool) -> StreamingResponse:
        it = aiter(pl.stream(req, pol))
        first = await anext(it)  # surfaces auth/limit/provider errors as a normal HTTP status

        def chunk(delta: dict[str, Any], finish: str | None = None, **extra: Any) -> str:
            return "data: " + json.dumps({
                "id": rid, "object": "chat.completion.chunk", "created": int(time.time()), "model": req.model,
                "choices": [{"index": 0, "delta": delta, "finish_reason": finish}], **extra}) + "\n\n"

        async def gen() -> AsyncIterator[str]:
            yield chunk({"role": "assistant", "content": ""})
            item: Any = first
            try:
                while True:
                    if isinstance(item, GatewayResult):
                        yield chunk({}, item.response.finish_reason)
                        if want_usage:
                            yield "data: " + json.dumps({
                                "id": rid, "object": "chat.completion.chunk", "created": int(time.time()),
                                "model": item.response.model, "choices": [], "usage": _usage(item)}) + "\n\n"
                        # Decisions are only known at the end of a stream, so send them as an SSE comment.
                        yield ": " + json.dumps(_headers(item)) + "\n\n"
                    else:
                        yield chunk({"content": item})
                    item = await anext(it)
            except StopAsyncIteration:
                pass
            except ProviderError as e:
                yield "data: " + json.dumps({"error": {"message": str(e), "type": e.kind}}) + "\n\n"
            yield "data: [DONE]\n\n"

        return StreamingResponse(gen(), media_type="text/event-stream")

    return app


def main() -> FastAPI:  # uvicorn --factory llmlens.gateway.app:main
    from llmlens.sdk.tracing import init_tracing

    init_tracing("gateway")
    return create_app()
