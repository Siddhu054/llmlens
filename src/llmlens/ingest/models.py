"""SQLAlchemy models. Times are UTC epoch seconds (float) so SQLite and PostgreSQL agree."""
from __future__ import annotations

import time
from typing import Any

from sqlalchemy import JSON, Float, ForeignKey, Index, Integer, String, Text, UniqueConstraint
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column

Json = JSON().with_variant(JSONB(), "postgresql")


class Base(DeclarativeBase):
    type_annotation_map = {dict[str, Any]: Json, list[Any]: Json}


class App(Base):
    __tablename__ = "apps"
    app_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    name: Mapped[str] = mapped_column(String(128), default="")
    owner: Mapped[str] = mapped_column(String(128), default="")
    budget: Mapped[dict[str, Any]] = mapped_column(default=dict)
    policies: Mapped[dict[str, Any]] = mapped_column(default=dict)


class Trace(Base):
    __tablename__ = "traces"
    trace_id: Mapped[str] = mapped_column(String(32), primary_key=True)
    app_id: Mapped[str] = mapped_column(String(64))
    session_id: Mapped[str | None] = mapped_column(String(128))
    started_at: Mapped[float]
    duration_ms: Mapped[float] = mapped_column(default=0.0)
    status: Mapped[str] = mapped_column(String(16), default="ok")
    user_feedback: Mapped[int | None]
    sampled: Mapped[int] = mapped_column(default=0)  # online-eval sampler already looked at it
    __table_args__ = (Index("ix_traces_app_time", "app_id", "started_at"),)


class Span(Base):
    __tablename__ = "spans"
    span_id: Mapped[str] = mapped_column(String(16), primary_key=True)
    trace_id: Mapped[str] = mapped_column(String(32), index=True)
    parent_id: Mapped[str | None] = mapped_column(String(16))
    kind: Mapped[str] = mapped_column(String(32))
    name: Mapped[str] = mapped_column(String(128))
    start: Mapped[float]
    end: Mapped[float]
    status: Mapped[str] = mapped_column(String(16), default="ok")
    attrs: Mapped[dict[str, Any]] = mapped_column(default=dict)


class LLMCall(Base):
    __tablename__ = "llm_calls"
    span_id: Mapped[str] = mapped_column(String(16), primary_key=True)
    trace_id: Mapped[str] = mapped_column(String(32), index=True)
    app_id: Mapped[str] = mapped_column(String(64))
    ts: Mapped[float]
    model: Mapped[str] = mapped_column(String(128), default="")
    provider: Mapped[str] = mapped_column(String(64), default="")
    prompt_id: Mapped[str | None] = mapped_column(String(128))
    prompt_version: Mapped[str | None] = mapped_column(String(64))
    in_tokens: Mapped[int] = mapped_column(default=0)
    out_tokens: Mapped[int] = mapped_column(default=0)
    cached_tokens: Mapped[int] = mapped_column(default=0)
    cost_usd: Mapped[float] = mapped_column(default=0.0)
    saved_usd: Mapped[float] = mapped_column(default=0.0)
    latency_ms: Mapped[float] = mapped_column(default=0.0)
    ttft_ms: Mapped[float] = mapped_column(default=0.0)
    cache_status: Mapped[str] = mapped_column(String(16), default="miss")
    route_reason: Mapped[str] = mapped_column(String(256), default="")
    error_type: Mapped[str | None] = mapped_column(String(64))
    __table_args__ = (Index("ix_calls_app_ts", "app_id", "ts"), Index("ix_calls_ts", "ts"))


class Prompt(Base):
    __tablename__ = "prompts"
    name: Mapped[str] = mapped_column(String(128), primary_key=True)
    created_at: Mapped[float] = mapped_column(default=time.time)


class PromptVersion(Base):
    __tablename__ = "prompt_versions"
    id: Mapped[int] = mapped_column(primary_key=True)
    name: Mapped[str] = mapped_column(ForeignKey("prompts.name"))
    version: Mapped[str] = mapped_column(String(64))
    template: Mapped[str] = mapped_column(Text)
    content_hash: Mapped[str] = mapped_column(String(64))
    variables: Mapped[list[Any]] = mapped_column(default=list)
    labels: Mapped[list[Any]] = mapped_column(default=list)
    created_by: Mapped[str] = mapped_column(String(128), default="git")
    changelog: Mapped[str] = mapped_column(Text, default="")
    diff_from: Mapped[str | None] = mapped_column(String(64))
    gate_passed: Mapped[int] = mapped_column(default=0)
    created_at: Mapped[float] = mapped_column(default=time.time)
    __table_args__ = (UniqueConstraint("name", "version"),)


class Rollout(Base):
    __tablename__ = "rollouts"
    id: Mapped[int] = mapped_column(primary_key=True)
    prompt: Mapped[str] = mapped_column(String(128), index=True)
    mode: Mapped[str] = mapped_column(String(16))  # ab | shadow | canary
    base_version: Mapped[str] = mapped_column(String(64))
    candidate_version: Mapped[str] = mapped_column(String(64))
    percent: Mapped[float] = mapped_column(default=10.0)
    status: Mapped[str] = mapped_column(String(16), default="active")  # active | promoted | rolled_back | stopped
    evidence: Mapped[dict[str, Any]] = mapped_column(default=dict)
    created_at: Mapped[float] = mapped_column(default=time.time)


class EvalDataset(Base):
    __tablename__ = "eval_datasets"
    id: Mapped[int] = mapped_column(primary_key=True)
    app_id: Mapped[str] = mapped_column(String(64))
    version: Mapped[str] = mapped_column(String(64))
    n: Mapped[int] = mapped_column(Integer)
    __table_args__ = (UniqueConstraint("app_id", "version"),)


class EvalRun(Base):
    __tablename__ = "eval_runs"
    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    app_id: Mapped[str] = mapped_column(String(64), index=True)
    dataset_version: Mapped[str] = mapped_column(String(64))
    config: Mapped[dict[str, Any]] = mapped_column(default=dict)
    aggregates: Mapped[dict[str, Any]] = mapped_column(default=dict)
    gate: Mapped[dict[str, Any]] = mapped_column(default=dict)
    created_at: Mapped[float] = mapped_column(default=time.time)


class EvalResult(Base):
    __tablename__ = "eval_results"
    id: Mapped[int] = mapped_column(primary_key=True)
    run_id: Mapped[str] = mapped_column(String(64), index=True)
    example_id: Mapped[str] = mapped_column(String(64))
    scores: Mapped[dict[str, Any]] = mapped_column(default=dict)
    output: Mapped[str] = mapped_column(Text, default="")


class OnlineScore(Base):
    __tablename__ = "online_scores"
    id: Mapped[int] = mapped_column(primary_key=True)
    trace_id: Mapped[str] = mapped_column(String(32), index=True)
    app_id: Mapped[str] = mapped_column(String(64))
    model: Mapped[str] = mapped_column(String(128), default="")
    prompt_version: Mapped[str | None] = mapped_column(String(64))
    evaluator: Mapped[str] = mapped_column(String(64))
    score: Mapped[float] = mapped_column(Float)
    rationale: Mapped[str] = mapped_column(Text, default="")
    judged_by: Mapped[str] = mapped_column(String(128), default="")
    ts: Mapped[float]
    __table_args__ = (Index("ix_online_app_ts", "app_id", "ts"),)


class Alert(Base):
    __tablename__ = "alerts"
    id: Mapped[int] = mapped_column(primary_key=True)
    type: Mapped[str] = mapped_column(String(64))
    app_id: Mapped[str] = mapped_column(String(64), index=True)
    severity: Mapped[str] = mapped_column(String(16))
    window: Mapped[str] = mapped_column(String(64), default="")
    evidence: Mapped[dict[str, Any]] = mapped_column(default=dict)
    status: Mapped[str] = mapped_column(String(16), default="open")
    dedup_key: Mapped[str] = mapped_column(String(128), index=True)
    count: Mapped[int] = mapped_column(default=1)
    ts: Mapped[float]


class Rollup(Base):
    """Time buckets; one table with a ``res`` column (60 s or 3600 s) instead of two tables."""

    __tablename__ = "rollups"
    id: Mapped[int] = mapped_column(primary_key=True)
    res: Mapped[int]
    bucket: Mapped[float]
    app_id: Mapped[str] = mapped_column(String(64))
    model: Mapped[str] = mapped_column(String(128))
    prompt_version: Mapped[str] = mapped_column(String(64), default="")
    requests: Mapped[int]
    errors: Mapped[int]
    cache_hits: Mapped[int]
    tokens: Mapped[int]
    cost_usd: Mapped[float]
    saved_usd: Mapped[float]
    p50_ms: Mapped[float]
    p95_ms: Mapped[float]
    p99_ms: Mapped[float]
    ttft_ms: Mapped[float]
    __table_args__ = (UniqueConstraint("res", "bucket", "app_id", "model", "prompt_version"),
                      Index("ix_rollup_q", "res", "app_id", "bucket"))


class BudgetOverride(Base):
    __tablename__ = "budgets"
    app_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    daily_usd: Mapped[float | None]
    monthly_usd: Mapped[float | None]


class Comparison(Base):
    __tablename__ = "comparisons"
    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    data: Mapped[dict[str, Any]] = mapped_column(default=dict)
    created_at: Mapped[float] = mapped_column(default=time.time)
