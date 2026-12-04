"""Platform API: ingestion + dashboard endpoints."""
from __future__ import annotations

import hmac
import time
import uuid
from typing import Any

from fastapi import Depends, FastAPI, Header, HTTPException
from fastapi.responses import Response
from pydantic import BaseModel, Field
from sqlalchemy import select

from llmlens.config import get_settings, load_yaml
from llmlens.detect.clusters import cluster, failing_queries, top_queries
from llmlens.embeddings import get_embedder
from llmlens.gateway.auth import AppRegistry
from llmlens.gateway.budgets import forecast_month_end
from llmlens.ingest.models import (
    Alert,
    App,
    BudgetOverride,
    Comparison,
    EvalResult,
    EvalRun,
    OnlineScore,
    Span,
    Trace,
)
from llmlens.ingest.rollups import aggregate, fetch_calls, series
from llmlens.ingest.store import SqlTraceStore
from llmlens.prompts.registry import PromptRegistry
from llmlens.prompts.rollout import RolloutManager


class SpanIn(BaseModel):
    trace_id: str = Field(pattern=r"^[0-9a-f]{32}$")
    span_id: str = Field(pattern=r"^[0-9a-f]{16}$")
    parent_id: str | None = None
    name: str = Field(max_length=128)
    kind: str = Field("span", max_length=32)
    start: float
    end: float
    status: str = "ok"
    app_id: str | None = Field(None, max_length=64)
    attrs: dict[str, Any] = Field(default_factory=dict)


class SpanBatch(BaseModel):
    spans: list[SpanIn] = Field(max_length=2000)


class FeedbackIn(BaseModel):
    trace_id: str
    value: int = Field(ge=-1, le=1)


class PromptIn(BaseModel):
    name: str
    version: str
    template: str
    changelog: str = ""


class PromoteIn(BaseModel):
    version: str
    label: str = "prod"


class RolloutIn(BaseModel):
    mode: str
    base: str
    candidate: str
    percent: float = Field(10.0, ge=0, le=100)


class AppIn(BaseModel):
    app_id: str = Field(max_length=64)
    name: str = ""
    owner: str = ""


class BudgetIn(BaseModel):
    app_id: str
    daily_usd: float | None = None
    monthly_usd: float | None = None


class CompareIn(BaseModel):
    models: list[str]
    data: dict[str, Any] = Field(default_factory=dict)


class EvalRequest(BaseModel):
    app: str
    prompt_version: str | None = None
    limit: int | None = Field(None, ge=1, le=500)


class OnlineConfig(BaseModel):
    rate: float = Field(ge=0, le=1)


def row(o: Any) -> dict[str, Any]:
    return {c.name: getattr(o, c.name) for c in o.__table__.columns}


def create_app(store: SqlTraceStore | None = None) -> FastAPI:
    s = get_settings()
    st = store or SqlTraceStore(create=s.database_url.startswith("sqlite"))
    reg, roll = PromptRegistry(st), RolloutManager(st)
    app = FastAPI(title="LLMLens platform")
    app.state.store = st
    app.state.online_rate = s.online_eval_sample_rate
    app.state.rules = load_yaml("alerts.yaml")

    def auth(x_api_key: str = Header("")) -> None:
        """Admin key protects everything except health when ADMIN_API_KEY is set."""
        if s.admin_api_key and not hmac.compare_digest(x_api_key, s.admin_api_key):
            raise HTTPException(401, "admin key required")

    def window(frm: float | None, to: float | None) -> tuple[float, float]:
        t = to or time.time() + 1
        return (frm if frm is not None else t - 86400), t

    @app.get("/health")
    def health() -> dict[str, Any]:
        return {"status": "ok", **st.counts()}

    @app.get("/metrics")
    def prom() -> Response:
        from prometheus_client import CONTENT_TYPE_LATEST, generate_latest

        return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)

    # ---- ingest ----
    @app.post("/ingest/spans", dependencies=[Depends(auth)])
    def ingest(b: SpanBatch) -> dict[str, int]:
        return {"accepted": st.write_spans([x.model_dump() for x in b.spans])}

    @app.post("/ingest/feedback", dependencies=[Depends(auth)])
    def feedback(b: FeedbackIn) -> dict[str, bool]:
        if not st.feedback(b.trace_id, b.value):
            raise HTTPException(404, "unknown trace")
        return {"ok": True}

    # ---- apps ----
    def quality(db: Any, app_id: str, frm: float, to: float) -> float | None:
        v = list(db.scalars(select(OnlineScore.score).where(
            OnlineScore.app_id == app_id, OnlineScore.evaluator == "quality", OnlineScore.ts >= frm, OnlineScore.ts < to)))
        return sum(v) / len(v) if v else None

    @app.get("/apps", dependencies=[Depends(auth)])
    def apps(frm: float | None = None, to: float | None = None) -> list[dict[str, Any]]:
        f, t = window(frm, to)
        calls: dict[str, list[Any]] = {}
        for c in fetch_calls(st, f, t):
            calls.setdefault(c.app_id, []).append(c)
        out = []
        with st.session() as db:
            rows = list(db.scalars(select(App).order_by(App.app_id)))
            for a in rows:
                n_open = db.query(Alert).filter_by(app_id=a.app_id, status="open").count()
                g = aggregate(calls.get(a.app_id, []))
                out.append({**row(a), **g, "quality": quality(db, a.app_id, f, t), "open_alerts": n_open,
                            "health": "bad" if n_open and g["error_rate"] > 0.1 else "warn" if n_open else "ok"})
        return out

    @app.post("/apps", dependencies=[Depends(auth)])
    def add_app(b: AppIn) -> dict[str, Any]:
        with st.session.begin() as db:
            a = db.merge(App(app_id=b.app_id, name=b.name or b.app_id, owner=b.owner))
            db.flush()
            return row(a)

    @app.get("/apps/{app_id}/metrics", dependencies=[Depends(auth)])
    def app_metrics(app_id: str, frm: float | None = None, to: float | None = None, bucket: float = 300,
                    model: str | None = None, prompt_version: str | None = None, group_by: str | None = None) -> dict[str, Any]:
        f, t = window(frm, to)
        calls = fetch_calls(st, f, t, app_id, model, prompt_version)
        groups: dict[str, Any] = {}
        if group_by in ("model", "prompt_version", "cache_status", "error_type"):
            for k in {getattr(c, group_by) for c in calls}:
                groups[str(k)] = aggregate([c for c in calls if getattr(c, group_by) == k])
        with st.session() as db:
            qs = db.execute(select(OnlineScore.ts, OnlineScore.score).where(
                OnlineScore.app_id == app_id, OnlineScore.evaluator == "quality", OnlineScore.ts >= f, OnlineScore.ts < t)).all()
        qb: dict[float, list[float]] = {}
        for ts, sc in qs:
            qb.setdefault(ts // max(bucket, 1) * max(bucket, 1), []).append(sc)
        return {"total": aggregate(calls), "series": series(calls, max(bucket, 1)), "groups": groups,
                "quality": [{"t": k, "quality": sum(v) / len(v), "n": len(v)} for k, v in sorted(qb.items())]}

    # ---- traces ----
    @app.get("/traces", dependencies=[Depends(auth)])
    def traces(app_id: str | None = None, status: str | None = None, q: str | None = None, limit: int = 50,
               offset: int = 0) -> list[dict[str, Any]]:
        sel = select(Trace).order_by(Trace.started_at.desc()).limit(min(limit, 500)).offset(offset)
        if app_id:
            sel = sel.where(Trace.app_id == app_id)
        if status:
            sel = sel.where(Trace.status == status)
        if q:
            sel = sel.where(Trace.trace_id.startswith(q, autoescape=True))
        with st.session() as db:
            return [row(x) for x in db.scalars(sel)]

    @app.get("/traces/{trace_id}", dependencies=[Depends(auth)])
    def get_trace(trace_id: str) -> dict[str, Any]:
        with st.session() as db:
            t = db.get(Trace, trace_id)
            if t is None:
                raise HTTPException(404, "unknown trace")
            spans = [row(x) for x in db.scalars(select(Span).where(Span.trace_id == trace_id).order_by(Span.start))]
            scores = [row(x) for x in db.scalars(select(OnlineScore).where(OnlineScore.trace_id == trace_id))]
        return {**row(t), "spans": spans, "scores": scores}

    @app.delete("/traces/{trace_id}", dependencies=[Depends(auth)])
    def del_trace(trace_id: str) -> dict[str, int]:
        return {"deleted": st.delete_traces([trace_id])}

    # ---- prompts ----
    @app.get("/prompts", dependencies=[Depends(auth)])
    def prompts() -> list[dict[str, Any]]:
        out = []
        for n in reg.names():
            r = roll.active(n)
            out.append({"name": n, "versions": [row(v) for v in reg.versions(n)], "rollout": row(r) if r else None})
        return out

    @app.post("/prompts", dependencies=[Depends(auth)])
    def add_prompt(b: PromptIn) -> dict[str, Any]:
        try:
            return row(reg.register(b.name, b.version, b.template, changelog=b.changelog, created_by="api"))
        except ValueError as e:
            raise HTTPException(409, str(e)) from e

    @app.get("/prompts/{name}/versions", dependencies=[Depends(auth)])
    def versions(name: str) -> list[dict[str, Any]]:
        return [row(v) for v in reg.versions(name)]

    @app.post("/prompts/{name}/promote", dependencies=[Depends(auth)])
    def promote(name: str, b: PromoteIn) -> dict[str, bool]:
        try:
            reg.promote(name, b.version, b.label)
        except PermissionError as e:
            raise HTTPException(409, str(e)) from e
        except (KeyError, ValueError) as e:
            raise HTTPException(404, str(e)) from e
        return {"ok": True}

    @app.get("/prompts/{name}/diff", dependencies=[Depends(auth)])
    def diff(name: str, a: str, b: str) -> dict[str, str]:
        try:
            return {"diff": reg.diff(name, a, b)}
        except KeyError as e:
            raise HTTPException(404, str(e)) from e

    @app.post("/prompts/{name}/rollout", dependencies=[Depends(auth)])
    def rollout(name: str, b: RolloutIn) -> dict[str, int]:
        try:
            return {"id": roll.start(name, b.mode, b.base, b.candidate, b.percent)}
        except ValueError as e:
            raise HTTPException(400, str(e)) from e

    @app.get("/prompts/{name}/live", dependencies=[Depends(auth)])
    def prompt_live(name: str, frm: float | None = None, to: float | None = None) -> dict[str, Any]:
        f, t = window(frm, to)
        g: dict[str, list[Any]] = {}
        for c in fetch_calls(st, f, t):
            if c.prompt_id == name:
                g.setdefault(c.prompt_version or "-", []).append(c)
        return {v: aggregate(c) for v, c in g.items()}

    # ---- evals ----
    @app.post("/evals/run", dependencies=[Depends(auth)])
    async def eval_run(b: EvalRequest) -> dict[str, Any]:
        from llmlens.config import ROOT
        from llmlens.evals.record_replay import RecordReplayProvider, UnknownRequest
        from llmlens.evals.runner import persist, run_eval

        if b.app not in AppRegistry().apps:
            raise HTTPException(404, "unknown app")
        # The API only replays: starting paid live runs is left to the CLI/CI.
        prov = RecordReplayProvider(None, ROOT / "evals" / "cassettes" / f"{b.app}.jsonl", "replay")
        try:
            run, gate = await run_eval(b.app, prov, version=b.prompt_version, limit=b.limit, skip={"judge", "ragas"})
        except (UnknownRequest, FileNotFoundError) as e:
            raise HTTPException(409, str(e)) from e
        return {"id": persist(run, gate, st), "passed": gate.passed}

    @app.get("/evals/runs", dependencies=[Depends(auth)])
    def eval_runs(app_id: str | None = None, limit: int = 100) -> list[dict[str, Any]]:
        q = select(EvalRun).order_by(EvalRun.created_at.desc()).limit(min(limit, 500))
        if app_id:
            q = q.where(EvalRun.app_id == app_id)
        with st.session() as db:
            return [row(r) for r in db.scalars(q)]

    @app.get("/evals/runs/{rid}", dependencies=[Depends(auth)])
    def eval_get(rid: str) -> dict[str, Any]:
        with st.session() as db:
            r = db.get(EvalRun, rid)
            if r is None:
                raise HTTPException(404, "unknown run")
            return {**row(r), "results": [row(x) for x in db.scalars(select(EvalResult).where(EvalResult.run_id == rid))]}

    @app.post("/evals/baseline", dependencies=[Depends(auth)])
    def eval_baseline() -> None:
        # Baselines are reviewed files in Git, never changed by an API call.
        raise HTTPException(405, "use `llmlens baseline update` and open a pull request")

    @app.get("/evals/calibration", dependencies=[Depends(auth)])
    def calibration() -> dict[str, Any]:
        import json

        from llmlens.config import ROOT

        p = ROOT / "evals" / "reports" / "calibration.json"
        return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}

    # ---- online ----
    @app.get("/online/scores", dependencies=[Depends(auth)])
    def online(app_id: str | None = None, limit: int = 200) -> list[dict[str, Any]]:
        q = select(OnlineScore).order_by(OnlineScore.ts.desc()).limit(min(limit, 1000))
        if app_id:
            q = q.where(OnlineScore.app_id == app_id)
        with st.session() as db:
            return [row(r) for r in db.scalars(q)]

    @app.post("/online/config", dependencies=[Depends(auth)])
    def online_cfg(b: OnlineConfig) -> dict[str, float]:
        app.state.online_rate = b.rate
        return {"rate": b.rate}

    # ---- alerts ----
    @app.get("/alerts", dependencies=[Depends(auth)])
    def alerts(status: str | None = None, app_id: str | None = None, limit: int = 200) -> list[dict[str, Any]]:
        q = select(Alert).order_by(Alert.ts.desc()).limit(min(limit, 1000))
        if status:
            q = q.where(Alert.status == status)
        if app_id:
            q = q.where(Alert.app_id == app_id)
        with st.session() as db:
            return [row(r) for r in db.scalars(q)]

    @app.post("/alerts/{aid}/ack", dependencies=[Depends(auth)])
    def ack(aid: int) -> dict[str, bool]:
        with st.session.begin() as db:
            a = db.get(Alert, aid)
            if a is None:
                raise HTTPException(404, "unknown alert")
            a.status = "acknowledged"
        return {"ok": True}

    @app.get("/alerts/rules", dependencies=[Depends(auth)])
    def rules() -> dict[str, Any]:
        return app.state.rules

    @app.put("/alerts/rules", dependencies=[Depends(auth)])
    def put_rules(b: dict[str, Any]) -> dict[str, Any]:
        if not all({"name", "metric", "kind", "severity"} <= set(r) for r in b.get("rules", [{}])):
            raise HTTPException(400, "every rule needs name, metric, kind, severity")
        app.state.rules = b
        return b

    # ---- analysis ----
    @app.get("/failures/clusters", dependencies=[Depends(auth)])
    def clusters(app_id: str | None = None, frm: float | None = None, to: float | None = None) -> dict[str, Any]:
        f, t = window(frm, to)
        return {"clusters": cluster(failing_queries(st, f, t, app_id)[:2000], get_embedder()),
                "slow": top_queries(st, f, t, "latency_ms", 10), "expensive": top_queries(st, f, t, "cost_usd", 10)}

    @app.get("/cost/summary", dependencies=[Depends(auth)])
    def cost(frm: float | None = None, to: float | None = None) -> dict[str, Any]:
        f, t = window(frm, to)
        calls = fetch_calls(st, f, t)

        def by(k: str) -> dict[str, float]:
            out: dict[str, float] = {}
            for c in calls:
                key = str(getattr(c, k) or "-")
                out[key] = out.get(key, 0.0) + c.cost_usd
            return out

        return {"total": sum(c.cost_usd for c in calls), "saved_by_cache": sum(c.saved_usd for c in calls),
                "by_app": by("app_id"), "by_model": by("model"), "by_prompt": by("prompt_id"),
                "pricing_as_of": load_yaml("pricing.yaml").get("as_of"), "budgets": budgets()}

    @app.get("/cost/forecast", dependencies=[Depends(auth)])
    def forecast() -> dict[str, Any]:
        now = time.time()
        g = time.gmtime(now)
        import calendar

        month = calendar.timegm((g.tm_year, g.tm_mon, 1, 0, 0, 0))
        out = {}
        mtd: dict[str, float] = {}
        days: dict[str, dict[int, float]] = {}
        for c in fetch_calls(st, min(month, now - 7 * 86400), now + 1):
            if c.ts >= month:
                mtd[c.app_id] = mtd.get(c.app_id, 0.0) + c.cost_usd
            d = days.setdefault(c.app_id, {})
            d[int(c.ts // 86400)] = d.get(int(c.ts // 86400), 0.0) + c.cost_usd
        for a, d in days.items():
            out[a] = {"month_to_date": mtd.get(a, 0.0), "forecast": forecast_month_end(mtd.get(a, 0.0), list(d.values()))}
        return out

    def budgets() -> dict[str, Any]:
        out = {a.app_id: {"daily_usd": a.daily_budget_usd, "monthly_usd": a.monthly_budget_usd} for a in AppRegistry().apps.values()}
        with st.session() as db:
            for b in db.scalars(select(BudgetOverride)):
                out[b.app_id] = {"daily_usd": b.daily_usd, "monthly_usd": b.monthly_usd}
        return out

    @app.get("/budgets", dependencies=[Depends(auth)])
    def get_budgets() -> dict[str, Any]:
        return budgets()

    @app.put("/budgets", dependencies=[Depends(auth)])
    def put_budget(b: BudgetIn) -> dict[str, Any]:
        with st.session.begin() as db:
            db.merge(BudgetOverride(app_id=b.app_id, daily_usd=b.daily_usd, monthly_usd=b.monthly_usd))
        return budgets()

    # ---- comparisons and benchmark ----
    @app.post("/compare/models", dependencies=[Depends(auth)])
    def compare(b: CompareIn) -> dict[str, str]:
        cid = uuid.uuid4().hex[:12]
        with st.session.begin() as db:
            db.add(Comparison(id=cid, data={"models": b.models, **b.data}))
        return {"id": cid}

    @app.get("/compare/{cid}", dependencies=[Depends(auth)])
    def compare_get(cid: str) -> dict[str, Any]:
        if cid == "latest-benchmark":
            import json

            from llmlens.config import ROOT

            p = ROOT / "bench" / "results" / "summary.json"
            return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}
        with st.session() as db:
            c = db.get(Comparison, cid)
            if c is None:
                raise HTTPException(404, "unknown comparison")
            return c.data

    return app


def main() -> FastAPI:
    return create_app()
