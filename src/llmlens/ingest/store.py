"""Trace store on SQLAlchemy (PostgreSQL in deployment, SQLite for tests and quick local runs)."""
from __future__ import annotations

from collections.abc import Iterable
from typing import Any

from sqlalchemy import create_engine, delete, event, func, select
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.pool import StaticPool

from llmlens.config import get_settings
from llmlens.ingest.models import Alert, App, Base, LLMCall, OnlineScore, Span, Trace
from llmlens.redact import scrub


def make_engine(url: str | None = None) -> Engine:
    url = url or get_settings().database_url
    if url.startswith("sqlite"):
        kw: dict[str, Any] = {"connect_args": {"check_same_thread": False, "timeout": 30}}
        if url in ("sqlite://", "sqlite:///:memory:"):
            kw["poolclass"] = StaticPool
        eng = create_engine(url, **kw)

        @event.listens_for(eng, "connect")
        def _pragma(conn: Any, _: Any) -> None:
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("PRAGMA synchronous=NORMAL")

        return eng
    return create_engine(url, pool_pre_ping=True, pool_size=5)


class SqlTraceStore:
    def __init__(self, engine: Engine | None = None, mode: str | None = None, create: bool = False):
        self.engine = engine or make_engine()
        self.mode = mode or get_settings().store_prompts
        self.session = sessionmaker(self.engine, expire_on_commit=False)
        if create:
            Base.metadata.create_all(self.engine)

    def write_spans(self, spans: list[dict[str, Any]], attempts: int = 4) -> int:
        """Idempotent: a span id that already exists is skipped (exporter retries are safe).

        Services export spans of the same trace concurrently (an app and the gateway it calls), so two
        transactions can both see no trace/app/span row and both insert it. The loser retries; on the
        retry it sees the winner's rows and updates them instead.
        """
        from sqlalchemy.exc import IntegrityError

        for i in range(attempts):
            try:
                return self._write_spans(spans)
            except IntegrityError:
                if i == attempts - 1:
                    raise
        return 0

    def _write_spans(self, spans: list[dict[str, Any]]) -> int:
        uniq = {s["span_id"]: s for s in spans}
        with self.session.begin() as db:
            have = set(db.scalars(select(Span.span_id).where(Span.span_id.in_(list(uniq)))))
            new = [scrub(s, self.mode) for sid, s in uniq.items() if sid not in have]
            apps = {s.get("app_id") or "unknown" for s in new}
            known = set(db.scalars(select(App.app_id).where(App.app_id.in_(apps))))
            db.add_all(App(app_id=a, name=a) for a in apps - known)
            for s in new:
                a = s.get("attrs", {})
                db.add(Span(span_id=s["span_id"], trace_id=s["trace_id"], parent_id=s.get("parent_id"),
                            kind=s.get("kind", "span"), name=s["name"], start=s["start"], end=s["end"],
                            status=s.get("status", "ok"), attrs=a))
                if s.get("kind") == "llm":
                    db.add(self._call(s, a))
            self._update_traces(db, new)
        return len(new)

    @staticmethod
    def _call(s: dict[str, Any], a: dict[str, Any]) -> LLMCall:
        return LLMCall(
            span_id=s["span_id"], trace_id=s["trace_id"], app_id=s.get("app_id") or "unknown", ts=s["start"],
            model=a.get("gen_ai.response.model") or a.get("gen_ai.request.model") or "",
            provider=a.get("gen_ai.provider.name", ""), prompt_id=a.get("llmlens.prompt_id"),
            prompt_version=a.get("llmlens.prompt_version"), in_tokens=a.get("gen_ai.usage.input_tokens", 0),
            out_tokens=a.get("gen_ai.usage.output_tokens", 0),
            cached_tokens=a.get("gen_ai.usage.cache_read.input_tokens", 0), cost_usd=a.get("llmlens.cost_usd", 0.0),
            saved_usd=a.get("llmlens.saved_usd", 0.0),
            latency_ms=a.get("llmlens.latency_ms", (s["end"] - s["start"]) * 1000),
            ttft_ms=a.get("llmlens.ttft_ms", 0.0), cache_status=a.get("llmlens.cache", "miss"),
            route_reason=str(a.get("llmlens.route_reason", ""))[:256], error_type=a.get("error.type"))

    @staticmethod
    def _update_traces(db: Session, new: list[dict[str, Any]]) -> None:
        groups: dict[str, list[dict[str, Any]]] = {}
        for s in new:
            groups.setdefault(s["trace_id"], []).append(s)
        old = {t.trace_id: t for t in db.scalars(select(Trace).where(Trace.trace_id.in_(list(groups))))}
        for tid, ss in groups.items():
            start, end = min(s["start"] for s in ss), max(s["end"] for s in ss)
            err = any(s.get("status") == "error" for s in ss)
            sess = next((s["attrs"].get("llmlens.session") for s in ss if s["attrs"].get("llmlens.session")), None)
            root = next((s for s in ss if not s.get("parent_id")), ss[0])
            t = old.get(tid)
            if t is None:
                db.add(Trace(trace_id=tid, app_id=root.get("app_id") or "unknown", session_id=sess, started_at=start,
                             duration_ms=(end - start) * 1000, status="error" if err else "ok"))
                continue
            t_end = max(t.started_at + t.duration_ms / 1000, end)
            t.started_at = min(t.started_at, start)
            t.duration_ms = (t_end - t.started_at) * 1000
            t.session_id = t.session_id or sess
            if err:
                t.status = "error"
            if not root.get("parent_id"):
                t.app_id = root.get("app_id") or t.app_id

    def feedback(self, trace_id: str, value: int) -> bool:
        with self.session.begin() as db:
            t = db.get(Trace, trace_id)
            if t is None:
                return False
            t.user_feedback = value
            return True

    def delete_traces(self, trace_ids: Iterable[str]) -> int:
        ids = list(trace_ids)
        with self.session.begin() as db:
            for m in (Span, LLMCall, OnlineScore):
                db.execute(delete(m).where(m.trace_id.in_(ids)))
            return db.execute(delete(Trace).where(Trace.trace_id.in_(ids))).rowcount  # type: ignore[attr-defined]

    def apply_retention(self, older_than: float) -> int:
        with self.session() as db:
            ids = list(db.scalars(select(Trace.trace_id).where(Trace.started_at < older_than)))
        return sum(self.delete_traces(ids[i:i + 500]) for i in range(0, len(ids), 500))

    def counts(self) -> dict[str, int]:
        with self.session() as db:
            return {m.__tablename__: db.scalar(select(func.count()).select_from(m)) or 0
                    for m in (Trace, Span, LLMCall, OnlineScore, Alert)}
