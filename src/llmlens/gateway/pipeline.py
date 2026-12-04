"""The request pipeline: limits -> optimize -> caches -> route -> call -> account -> store -> span."""
from __future__ import annotations

import logging
import time
from collections.abc import AsyncIterator, Awaitable
from typing import Any, TypeVar

from opentelemetry import propagate
from opentelemetry.context import Context
from opentelemetry.trace import SpanKind, Status, StatusCode
from pydantic import BaseModel, Field

from llmlens.gateway.auth import AppPolicy
from llmlens.gateway.budgets import BudgetManager
from llmlens.gateway.cache.exact import ExactCache
from llmlens.gateway.cache.policy import CachePolicy
from llmlens.gateway.cache.semantic import SemanticCache
from llmlens.gateway.pricing import PriceBook
from llmlens.gateway.providers import ResilientProvider
from llmlens.gateway.router.cascade import CascadeRouter
from llmlens.gateway.tokens import OptimizeConfig, optimize
from llmlens.interfaces import LLMRequest, LLMResponse, ProviderError, RouteDecision, Router, content_text
from llmlens.sdk.tracing import get_tracer

log = logging.getLogger("llmlens.gateway")
T = TypeVar("T")


class LimitError(Exception):
    def __init__(self, kind: str):
        super().__init__(kind)
        self.kind = kind


class GatewayResult(BaseModel):
    response: LLMResponse
    cache: str = "miss"
    route_reason: str = ""
    cost_usd: float | None = 0.0
    trace_id: str = ""
    latency_ms: float = 0.0
    overhead_ms: float = 0.0
    escalated: bool = False
    wasted_cost_usd: float = 0.0
    similarity: float | None = None
    cached_from: str | None = None
    cached_query: str | None = None
    optimizations: list[str] = Field(default_factory=list)
    budget_state: str = "ok"


async def safe(aw: Awaitable[T], default: T, what: str) -> T:
    """Degrade gracefully: an unavailable cache/limit store must not fail user requests."""
    try:
        return await aw
    except Exception as e:
        log.warning("%s unavailable, continuing: %s", what, type(e).__name__)
        return default


class Pipeline:
    def __init__(self, provider: ResilientProvider, router: Router, prices: PriceBook, *,
                 strong: str, cheap: str, exact: ExactCache | None = None, semantic: SemanticCache | None = None,
                 policy: CachePolicy | None = None, budgets: BudgetManager | None = None,
                 optimize_cfg: OptimizeConfig | None = None, max_output_tokens: int = 2048):
        self.provider, self.router, self.prices = provider, router, prices
        self.strong, self.cheap = strong, cheap
        self.exact, self.semantic = exact, semantic
        self.policy = policy or CachePolicy()
        self.budgets, self.opt, self.max_out = budgets, optimize_cfg, max_output_tokens

    # ---- steps -------------------------------------------------------------------------------
    async def admit(self, app: AppPolicy) -> str:
        """Rate limit + budget. Raises LimitError; returns budget state (hard only if downgrading)."""
        if not self.budgets:
            return "ok"
        if not await safe(self.budgets.allow_request(app), True, "rate limiter"):
            raise LimitError("rate_limit_exceeded")
        state = await safe(self.budgets.check(app), "ok", "budgets")
        if state == "hard" and app.on_hard_limit != "downgrade":
            raise LimitError("budget_exceeded")
        if state == "soft":
            log.warning("app %s is above its soft budget", app.app_id)
        return state

    def decide(self, req: LLMRequest, app: AppPolicy, state: str) -> RouteDecision:
        allowed = app.models
        if state == "hard":
            d = RouteDecision(model=self.cheap, reason="budget:downgrade")
        elif req.model and req.model != "auto":
            d = RouteDecision(model=req.model, reason="explicit")
        else:
            d = self.router.route(req, allowed)
        if "*" not in allowed and d.model not in allowed:
            if d.reason == "explicit" or not allowed:
                raise LimitError("model_not_allowed")
            return RouteDecision(model=allowed[0], reason=d.reason + "+allowlist")
        return d

    def _cacheable(self, req: LLMRequest) -> tuple[bool, str]:
        if not (self.exact or self.semantic):
            return False, "disabled"
        return self.policy.request_ok(req)

    async def _lookup(self, req: LLMRequest, app: AppPolicy) -> GatewayResult | None:
        if self.exact and app.cache.get("exact", True):
            hit = await safe(self.exact.get(req, req.model), None, "exact cache")
            if hit:
                return GatewayResult(response=hit, cache="exact", route_reason="cache:exact")
        if self.semantic and app.cache.get("semantic", True):
            sem = await safe(self.semantic.lookup(req, req.model), None, "semantic cache")
            if sem:
                return GatewayResult(response=sem[0], cache="semantic", similarity=sem[1]["similarity"],
                                     cached_from=sem[1].get("trace"), cached_query=sem[1].get("source_query"),
                                     route_reason=f"cache:semantic sim={sem[1]['similarity']:.3f}")
        return None

    async def _store(self, req: LLMRequest, app: AppPolicy, resp: LLMResponse, trace_id: str) -> None:
        ok, _ = self.policy.response_ok(resp)
        if not ok:
            return
        if self.exact and app.cache.get("exact", True):
            await safe(self.exact.put(req, req.model, resp, trace_id), None, "exact cache")
        if self.semantic and app.cache.get("semantic", True):
            await safe(self.semantic.put(req, req.model, resp, trace_id), None, "semantic cache")

    def _prepare(self, req: LLMRequest) -> tuple[LLMRequest, list[str]]:
        applied: list[str] = []
        if self.opt:
            req, applied = optimize(req, self.opt)
        return req.model_copy(update={"max_tokens": min(req.max_tokens or self.max_out, self.max_out)}), applied

    def _cost(self, r: LLMResponse) -> float | None:
        return self.prices.cost(r.model, r.usage)

    def _span(self, req: LLMRequest) -> Any:
        ctx = propagate.extract({"traceparent": req.meta.traceparent}) if req.meta.traceparent else Context()
        return get_tracer("llmlens.gateway").start_span("llm.generate", context=ctx, kind=SpanKind.SERVER)

    def _annotate(self, span: Any, req: LLMRequest, res: GatewayResult) -> None:
        r = res.response
        hit = res.cache != "miss"
        a: dict[str, Any] = {
            "gen_ai.operation.name": "chat", "gen_ai.provider.name": r.provider, "gen_ai.request.model": req.model,
            "gen_ai.response.model": r.model, "gen_ai.usage.input_tokens": 0 if hit else r.usage.input_tokens,
            "gen_ai.usage.output_tokens": 0 if hit else r.usage.output_tokens,
            "gen_ai.usage.cache_read.input_tokens": 0 if hit else r.usage.cached_tokens,
            "gen_ai.response.finish_reasons": [r.finish_reason], "gen_ai.request.temperature": req.temperature,
            "llmlens.cost_usd": res.cost_usd if res.cost_usd is not None else 0.0,
            "llmlens.cost_unknown": res.cost_usd is None,
            "llmlens.latency_ms": res.latency_ms, "llmlens.ttft_ms": res.latency_ms if hit else r.ttft_ms,
            "llmlens.cache": res.cache, "llmlens.route_reason": res.route_reason,
            "llmlens.escalated": res.escalated, "llmlens.overhead_ms": res.overhead_ms,
            "llmlens.response": r.text, "llmlens.optimizations": res.optimizations,
        }
        if hit:
            # What the original call cost: an estimate of the saving from this hit.
            a["llmlens.saved_usd"] = self._cost(r) or 0.0
        if res.similarity is not None:
            a["llmlens.similarity"] = res.similarity
        if res.cached_from:
            a["llmlens.cached_from"] = res.cached_from
        if res.cached_query:
            a["llmlens.query"] = req.last_user().rsplit("\n\n", 1)[-1]
        span.set_attributes(a)

    @staticmethod
    def _base_attrs(span: Any, req: LLMRequest) -> None:
        m = req.meta
        a: dict[str, Any] = {"llmlens.app": m.app_id, "llmlens.kind": "llm", "llmlens.tags": m.tags,
                             "llmlens.prompt": "\n".join(f"{x['role']}: {content_text(x.get('content'))}" for x in req.messages)}
        for k, v in (("prompt_id", m.prompt_id), ("prompt_version", m.prompt_version), ("session", m.session_id)):
            if v:
                a["llmlens." + k] = v
        span.set_attributes(a)

    # ---- entry points ------------------------------------------------------------------------
    async def handle(self, req: LLMRequest, app: AppPolicy) -> GatewayResult:
        t0 = time.perf_counter()
        span = self._span(req)
        trace_id = format(span.get_span_context().trace_id, "032x")
        self._base_attrs(span, req)
        try:
            state = await self.admit(app)
            cacheable, why = self._cacheable(req)
            res = await self._lookup(req, app) if cacheable else None
            if res is None:
                res = await self._call(req, app, state, t0)
                if cacheable:
                    await self._store(req, app, res.response, trace_id)
                if self.budgets and res.cost_usd:
                    await safe(self.budgets.add(app.app_id, res.cost_usd), None, "budgets")
            else:
                res.latency_ms = (time.perf_counter() - t0) * 1000
                res.overhead_ms = res.latency_ms
            res.trace_id, res.budget_state = trace_id, state
            self._annotate(span, req, res)
            span.set_attribute("llmlens.cache_policy", why)
            return res
        except (ProviderError, LimitError) as e:
            self._fail(span, e, t0, req)
            raise
        finally:
            span.end()

    @staticmethod
    def _fail(span: Any, e: ProviderError | LimitError, t0: float, req: LLMRequest) -> None:
        span.set_attributes({"error.type": e.kind, "gen_ai.request.model": req.model,
                             "llmlens.latency_ms": (time.perf_counter() - t0) * 1000})
        span.set_status(Status(StatusCode.ERROR, e.kind))

    async def _call(self, req: LLMRequest, app: AppPolicy, state: str, t0: float) -> GatewayResult:
        d = self.decide(req, app, state)
        prep, applied = self._prepare(req)
        tp = time.perf_counter()
        resp = await self.provider.complete(prep, d.model, app.models)
        res = GatewayResult(response=resp, route_reason=d.reason, cost_usd=self._cost(resp), optimizations=applied)
        if resp.model != d.model:
            res.route_reason += f"+fallback:{d.model}"
        # Simulated/replayed providers report latency they did not really spend; honour the reported one.
        prov_ms, spent_ms = resp.latency_ms, (time.perf_counter() - tp) * 1000
        if d.cascade and isinstance(self.router, CascadeRouter):
            reason = self.router.escalate_reason(prep, resp)
            if reason and ("*" in app.models or self.strong in app.models):
                tp = time.perf_counter()
                try:
                    better = await self.provider.complete(prep, self.strong, app.models)
                except ProviderError:
                    res.route_reason += f"+escalation-failed:{reason}"  # keep the cheap answer
                else:
                    spent_ms += (time.perf_counter() - tp) * 1000
                    prov_ms += better.latency_ms
                    res.wasted_cost_usd = res.cost_usd or 0.0
                    c = self._cost(better)
                    res.cost_usd = None if c is None or res.cost_usd is None else c + res.cost_usd
                    better.ttft_ms += resp.latency_ms
                    res.response, res.escalated = better, True
                    res.route_reason += f"+escalated:{reason}"
        res.overhead_ms = max(0.0, (time.perf_counter() - t0) * 1000 - spent_ms)
        res.latency_ms = res.overhead_ms + (prov_ms if prov_ms > 0 else spent_ms)
        return res

    async def stream(self, req: LLMRequest, app: AppPolicy) -> AsyncIterator[str | GatewayResult]:
        """Yield text deltas then a final GatewayResult. Cascades need the whole answer, so they buffer."""
        t0 = time.perf_counter()
        span = self._span(req)
        trace_id = format(span.get_span_context().trace_id, "032x")
        self._base_attrs(span, req)
        try:
            state = await self.admit(app)
            cacheable, why = self._cacheable(req)
            res = await self._lookup(req, app) if cacheable else None
            if res is not None:
                res.latency_ms = res.overhead_ms = (time.perf_counter() - t0) * 1000
                yield res.response.text
            else:
                d = self.decide(req, app, state)
                if d.cascade:
                    res = await self._call(req, app, state, t0)
                    yield res.response.text
                else:
                    prep, applied = self._prepare(req)
                    final: LLMResponse | None = None
                    overhead = (time.perf_counter() - t0) * 1000
                    async for c in self.provider.stream(prep, d.model, app.models):
                        if isinstance(c, LLMResponse):
                            final = c
                        else:
                            yield c
                    if final is None:
                        raise ProviderError("server_error", "stream ended without a final response")
                    res = GatewayResult(response=final, route_reason=d.reason, cost_usd=self._cost(final),
                                        optimizations=applied, overhead_ms=overhead,
                                        latency_ms=(time.perf_counter() - t0) * 1000)
                if cacheable:
                    await self._store(req, app, res.response, trace_id)
                if self.budgets and res.cost_usd:
                    await safe(self.budgets.add(app.app_id, res.cost_usd), None, "budgets")
            res.trace_id, res.budget_state = trace_id, state
            self._annotate(span, req, res)
            span.set_attribute("llmlens.cache_policy", why)
            yield res
        except (ProviderError, LimitError) as e:
            self._fail(span, e, t0, req)
            raise
        finally:
            span.end()
