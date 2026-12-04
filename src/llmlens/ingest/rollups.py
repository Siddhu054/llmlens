"""Time-bucketed aggregates and the metric queries used by dashboards and detectors."""
from __future__ import annotations

from collections import defaultdict
from typing import Any

import numpy as np
from sqlalchemy import delete, select

from llmlens.ingest.models import LLMCall, OnlineScore, Rollup
from llmlens.ingest.store import SqlTraceStore


def pct(xs: list[float], q: float) -> float:
    return float(np.percentile(xs, q)) if xs else 0.0


def aggregate(calls: list[LLMCall]) -> dict[str, Any]:
    """Single source of truth for dashboard metrics. Latency percentiles use successful calls only."""
    n = len(calls)
    lat = [c.latency_ms for c in calls if not c.error_type]
    ttft = [c.ttft_ms for c in calls if not c.error_type and c.ttft_ms]
    err = sum(1 for c in calls if c.error_type)
    hits = sum(1 for c in calls if c.cache_status != "miss")
    cost = sum(c.cost_usd for c in calls)
    toks = sum(c.in_tokens + c.out_tokens for c in calls)
    return {
        "requests": n, "errors": err, "error_rate": err / n if n else 0.0, "cache_hits": hits,
        "cache_hit_rate": hits / n if n else 0.0, "tokens": toks, "tokens_per_request": toks / n if n else 0.0,
        "cost_usd": cost, "cost_per_request": cost / n if n else 0.0, "saved_usd": sum(c.saved_usd for c in calls),
        "p50_latency_ms": pct(lat, 50), "p95_latency_ms": pct(lat, 95), "p99_latency_ms": pct(lat, 99),
        "ttft_ms": pct(ttft, 50)}


def fetch_calls(store: SqlTraceStore, frm: float, to: float, app_id: str | None = None, model: str | None = None,
                prompt_version: str | None = None) -> list[LLMCall]:
    q = select(LLMCall).where(LLMCall.ts >= frm, LLMCall.ts < to).order_by(LLMCall.ts)
    if app_id:
        q = q.where(LLMCall.app_id == app_id)
    if model:
        q = q.where(LLMCall.model == model)
    if prompt_version:
        q = q.where(LLMCall.prompt_version == prompt_version)
    with store.session() as db:
        return list(db.scalars(q))


def series(calls: list[LLMCall], bucket_s: float) -> list[dict[str, Any]]:
    groups: dict[float, list[LLMCall]] = defaultdict(list)
    for c in calls:
        groups[c.ts // bucket_s * bucket_s].append(c)
    return [{"t": t, **aggregate(g)} for t, g in sorted(groups.items())]


def online_quality(store: SqlTraceStore, frm: float, to: float, app_id: str | None = None) -> list[OnlineScore]:
    q = select(OnlineScore).where(OnlineScore.ts >= frm, OnlineScore.ts < to)
    if app_id:
        q = q.where(OnlineScore.app_id == app_id)
    with store.session() as db:
        return list(db.scalars(q))


def build_rollups(store: SqlTraceStore, frm: float, to: float, res: int = 60) -> int:
    """Recompute every whole bucket that intersects [frm, to). Idempotent."""
    lo, hi = frm // res * res, -(-to // res) * res
    groups: dict[tuple[float, str, str, str], list[LLMCall]] = defaultdict(list)
    for c in fetch_calls(store, lo, hi):
        groups[(c.ts // res * res, c.app_id, c.model, c.prompt_version or "")].append(c)
    with store.session.begin() as db:
        db.execute(delete(Rollup).where(Rollup.res == res, Rollup.bucket >= lo, Rollup.bucket < hi))
        for (t, app, model, pv), g in groups.items():
            a = aggregate(g)
            db.add(Rollup(res=res, bucket=t, app_id=app, model=model, prompt_version=pv, requests=a["requests"],
                          errors=a["errors"], cache_hits=a["cache_hits"], tokens=a["tokens"], cost_usd=a["cost_usd"],
                          saved_usd=a["saved_usd"], p50_ms=a["p50_latency_ms"], p95_ms=a["p95_latency_ms"],
                          p99_ms=a["p99_latency_ms"], ttft_ms=a["ttft_ms"]))
    return len(groups)
