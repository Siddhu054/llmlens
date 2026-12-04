"""Feed per-minute metrics of every app into the detectors configured in alerts.yaml."""
from __future__ import annotations

from collections import Counter, defaultdict
from typing import Any

from sqlalchemy import select

from llmlens.detect.alerts import AlertManager, load_rules
from llmlens.detect.anomalies import EwmaSpike, Verdict
from llmlens.detect.drift import DriftDetector
from llmlens.detect.regression import Cusum
from llmlens.embeddings import get_embedder
from llmlens.ingest.models import LLMCall, Span
from llmlens.ingest.rollups import aggregate, fetch_calls, online_quality
from llmlens.ingest.store import SqlTraceStore
from llmlens.interfaces import Embedder
from llmlens.online.scoring import extract


class Monitor:
    def __init__(self, store: SqlTraceStore, alerts: AlertManager, rules: dict[str, Any] | None = None,
                 bucket_s: float = 60.0, embedder: Embedder | None = None):
        self.store, self.alerts, self.bucket_s = store, alerts, bucket_s
        cfg = rules or load_rules()
        self.rules, self.warmup = cfg["rules"], cfg.get("warmup_buckets", 10)
        self.det: dict[tuple[str, str], Any] = {}
        self.emb = embedder or get_embedder()
        self.drift: dict[str, DriftDetector] = {}
        self.streak: dict[tuple[str, str], int] = defaultdict(int)

    def _detector(self, rule: dict[str, Any], app: str) -> Any:
        key = (rule["name"], app)
        if key not in self.det:
            if rule["kind"] == "spike":
                self.det[key] = EwmaSpike(rule["direction"], rule.get("z", 5), warmup=self.warmup,
                                          min_ratio=rule.get("min_ratio", 0), min_delta=rule.get("min_delta", 0),
                                          confirm=rule.get("confirm", 1))
            elif rule["kind"] == "cusum":
                self.det[key] = Cusum(rule["direction"], rule.get("k", 0.5), rule.get("h", 6), self.warmup,
                                      rule.get("min_delta", 0))
        return self.det.get(key)

    def metrics(self, app: str, calls: list[LLMCall], frm: float, to: float, spans: dict[str, Span],
                retr: dict[str, list[float]]) -> dict[str, tuple[float, int]]:
        """metric -> (value, number of samples)."""
        a = aggregate(calls)
        n = len(calls)
        # Cache hits cost nothing, so per-request cost/latency is tracked on misses to isolate real changes.
        ok = [c for c in calls if not c.error_type and c.cache_status == "miss"]
        m = aggregate(ok)
        out = {"error_rate": (a["error_rate"], n), "cache_hit_rate": (a["cache_hit_rate"], n)}
        for k in ("p95_latency_ms", "cost_per_request", "tokens_per_request", "ttft_ms"):
            out[k] = (m[k], len(ok))
        scores: dict[str, list[float]] = defaultdict(list)
        for s in online_quality(self.store, frm, to, app):
            if s.evaluator != "quality" or s.rationale == "random":  # targeted samples would bias the trend
                scores[s.evaluator].append(s.score)
        for name, metric in (("quality", "quality"), ("schema", "schema_failure_rate")):
            if v := scores.get(name):
                mean = sum(v) / len(v)
                out[metric] = (1 - mean if name == "schema" else mean, len(v))
        if app in retr:
            out["retrieval_score"] = (sum(retr[app]) / len(retr[app]), len(retr[app]))
        dd = self.drift.setdefault(app, DriftDetector(self.emb))
        qs = [q for c in ok if c.span_id in spans and (q := extract(spans[c.span_id].attrs)[1])]
        if r := dd.add(qs):
            out["drift"] = (r["score"], dd.window)
        return out

    def tick(self, end: float) -> list[dict[str, Any]]:
        """Evaluate the bucket [end - bucket_s, end)."""
        frm = end - self.bucket_s
        by_app: dict[str, list[LLMCall]] = defaultdict(list)
        for c in fetch_calls(self.store, frm, end):
            by_app[c.app_id].append(c)
        with self.store.session() as db:
            sp = list(db.scalars(select(Span).where(Span.start >= frm, Span.start < end, Span.kind.in_(["llm", "retrieval"]))))
        spans = {s.span_id: s for s in sp if s.kind == "llm"}
        retr: dict[str, list[float]] = defaultdict(list)
        for s in sp:
            if s.kind == "retrieval" and (v := s.attrs.get("llmlens.chunk_scores")):
                retr[s.attrs.get("llmlens.app", "")].append(max(v))
        fired = []
        for app, calls in by_app.items():
            m = self.metrics(app, calls, frm, end, spans, retr)
            for rule in self.rules:
                if rule["metric"] not in m:
                    continue
                val, n = m[rule["metric"]]
                if n < rule.get("min_samples", 1):
                    continue
                if rule["kind"] == "threshold":
                    k = (rule["name"], app)
                    self.streak[k] = self.streak[k] + 1 if val > rule["above"] else 0
                    v = Verdict(self.streak[k] >= rule.get("confirm", 1), val, rule["above"], detail=f"{val:.2f} > {rule['above']}")
                else:
                    v = self._detector(rule, app).update(val)
                if v.alert:
                    ev = self.evidence(rule, calls, v, end)
                    if self.alerts.fire(rule, app, end, ev):
                        fired.append({"rule": rule["name"], "app": app, "ts": end, "evidence": ev})
        return fired

    @staticmethod
    def evidence(rule: dict[str, Any], calls: list[LLMCall], v: Verdict, end: float) -> dict[str, Any]:
        """What a person needs to find the cause: values, dominant model/version/error, example traces."""
        errs = [c for c in calls if c.error_type]
        worst = errs if rule["metric"] == "error_rate" and errs else sorted(
            calls, key=lambda c: -(c.cost_usd if "cost" in rule["metric"] else c.latency_ms))
        return {"metric": rule["metric"], "value": v.value, "baseline": v.baseline, "detail": v.detail, "window_end": end,
                "requests": len(calls), "errors": dict(Counter(c.error_type for c in errs)),
                "models": dict(Counter(c.model for c in calls)),
                "prompt_versions": dict(Counter(c.prompt_version or "-" for c in calls)),
                "example_traces": [c.trace_id for c in worst[:5]]}
