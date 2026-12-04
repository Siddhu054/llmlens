"""Failing / slow / expensive query analysis."""
from __future__ import annotations

from collections import Counter
from typing import Any

import numpy as np

from llmlens.gateway.tokens import words
from llmlens.ingest.rollups import fetch_calls
from llmlens.ingest.store import SqlTraceStore
from llmlens.interfaces import Embedder


def keyword_label(texts: list[str], background: Counter[str], k: int = 4) -> str:
    """Words that are over-represented in the cluster."""
    c = Counter(w for t in texts for w in words(t))
    tot = sum(background.values()) or 1
    n = sum(c.values()) or 1
    return ", ".join(w for w, _ in sorted(c.items(), key=lambda kv: -(kv[1] / n) * np.log((kv[1] / n) / ((background[kv[0]] + 1) / tot) + 1))[:k])


def cluster(items: list[dict[str, Any]], emb: Embedder, min_size: int = 5) -> list[dict[str, Any]]:
    """Group items ({query, trace_id, cost, reason}) with HDBSCAN; noise goes to 'other'."""
    if not items:
        return []
    texts = [i["query"] for i in items]
    bg = Counter(w for t in texts for w in words(t))
    if len(items) < 2 * min_size:
        labels = np.zeros(len(items), int)
    else:
        from sklearn.cluster import HDBSCAN

        labels = HDBSCAN(min_cluster_size=min_size, copy=True).fit_predict(emb.encode(texts))
    out = []
    for lb in sorted(set(labels)):
        g = [it for it, x in zip(items, labels, strict=True) if x == lb]
        out.append({"label": "other" if lb == -1 else keyword_label([i["query"] for i in g], bg), "count": len(g),
                    "cost_usd": sum(i.get("cost", 0.0) for i in g),
                    "reasons": dict(Counter(i.get("reason", "") for i in g).most_common(4)),
                    "examples": [{"trace_id": i["trace_id"], "query": i["query"][:200]} for i in g[:5]]})
    return sorted(out, key=lambda c: -c["count"])


def failing_queries(store: SqlTraceStore, frm: float, to: float, app_id: str | None = None,
                    low: float = 0.6) -> list[dict[str, Any]]:
    """Errors plus traces whose online quality is below ``low``."""
    from sqlalchemy import select

    from llmlens.ingest.models import OnlineScore, Span
    from llmlens.online.scoring import extract

    with store.session() as db:
        bad = {t: s for t, s in db.execute(select(OnlineScore.trace_id, OnlineScore.score).where(
            OnlineScore.evaluator == "quality", OnlineScore.score < low, OnlineScore.ts >= frm, OnlineScore.ts < to))}
        calls = [c for c in fetch_calls(store, frm, to, app_id) if c.error_type or c.trace_id in bad]
        attrs: dict[str, Any] = {}
        ids = [c.span_id for c in calls]
        for i in range(0, len(ids), 500):
            attrs |= {sid: a for sid, a in db.execute(select(Span.span_id, Span.attrs).where(Span.span_id.in_(ids[i:i + 500])))}
    return [{"query": extract(attrs.get(c.span_id, {}))[1], "trace_id": c.trace_id, "cost": c.cost_usd,
             "reason": c.error_type or f"low_quality<{low}"} for c in calls]


def top_queries(store: SqlTraceStore, frm: float, to: float, by: str, n: int = 20) -> list[dict[str, Any]]:
    calls = sorted(fetch_calls(store, frm, to), key=lambda c: -getattr(c, by))[:n]
    return [{"trace_id": c.trace_id, "app_id": c.app_id, "model": c.model, "latency_ms": c.latency_ms,
             "cost_usd": c.cost_usd, "tokens": c.in_tokens + c.out_tokens} for c in calls]
