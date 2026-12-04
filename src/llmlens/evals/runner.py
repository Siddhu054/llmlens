"""Run an eval.yaml: build requests, call the model, score, gate, report."""
from __future__ import annotations

import json
import time
import uuid
from pathlib import Path
from typing import Any

import yaml

from llmlens.config import ROOT, get_settings
from llmlens.evals.dataset import load_dataset
from llmlens.evals.evaluators.deterministic import Deterministic
from llmlens.evals.evaluators.judge import Judge, family
from llmlens.evals.gate import GateConfig, GateResult, decide
from llmlens.gateway.pricing import PriceBook
from llmlens.interfaces import Evaluator, LLMProvider

EVALS = ROOT / "evals"


class CostBudgetExceeded(Exception):
    pass


def load_config(app: str) -> dict[str, Any]:
    return yaml.safe_load((EVALS / app / "eval.yaml").read_text(encoding="utf-8"))


def make_target(app: str, version: str | None, retriever: Any = None, fault: str | None = None) -> Any:
    """In-process target: example -> (LLMRequest, extra outputs). Same prompt builder the app uses."""
    if app == "docsqa":
        from llmlens.apps.docsqa import core as qa

        r = retriever or qa.Retriever.from_file()
        by = {d["id"]: d["text"] for d in r.docs}

        def t(ex: dict[str, Any]) -> tuple[Any, dict[str, Any]]:
            req, ids = qa.build_request(ex["input"], r, version)
            if fault == "broken_retrieval":
                ids = [d["id"] for d in r.docs[:4]]
                tpl = req.messages[0]["content"]
                req = req.model_copy(update={"messages": qa.build_messages(ex["input"], [by[i] for i in ids], tpl)})
            return req, {"chunk_ids": ids, "contexts": [by[i] for i in ids]}

        return t
    if app == "tickettriage":
        from llmlens.apps.tickettriage import core as tt

        return lambda ex: (tt.build_request(ex["input"], version), {})
    if app == "summarizer":
        from llmlens.apps.summarizer import core as sm

        return lambda ex: (sm.build_request(ex["input"], version), {})
    raise ValueError(app)


def make_evaluators(cfg: dict[str, Any], provider: LLMProvider, judge_model: str, skip: set[str]) -> list[Evaluator]:
    out: list[Evaluator] = []
    for raw in cfg["evaluators"]:
        e = {k: v for k, v in raw.items() if k not in ("threshold", "gating")}
        kind, name = e.pop("type"), e.pop("name")
        if kind in skip:
            continue
        if kind == "deterministic":
            out.append(Deterministic(name, **e))
        elif kind == "judge":
            out.append(Judge(provider, judge_model, e["rubric"], name, e.get("scale", "binary")))
        elif kind == "ragas":
            from llmlens.embeddings import get_embedder
            from llmlens.evals.evaluators.ragas_eval import RagasEvaluator

            out.append(RagasEvaluator(name, provider, judge_model, get_embedder()))
        else:
            raise ValueError(f"unknown evaluator type {kind}")
    return out


def baseline_path(app: str) -> Path:
    return EVALS / "baselines" / f"{app}.json"


def load_baseline(app: str) -> dict[str, Any] | None:
    p = baseline_path(app)
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


async def run_eval(app: str, provider: LLMProvider, *, model: str | None = None, judge_model: str | None = None,
                   version: str | None = None, limit: int | None = None, skip: set[str] | None = None,
                   baseline: dict[str, Any] | None = None, use_baseline: bool = True, fault: str | None = None,
                   target: Any = None, examples: list[dict[str, Any]] | None = None,
                   cfg: dict[str, Any] | None = None) -> tuple[dict[str, Any], GateResult]:
    """Return (run record with per-example scores, gate decision)."""
    s = get_settings()
    cfg = cfg or load_config(app)
    model, judge_model = model or s.model_strong, judge_model or s.model_judge
    dsv = "inline"
    if examples is None:
        examples, dsv = load_dataset(ROOT / cfg["dataset"])
    examples = examples[:limit] if limit else examples
    target = target or make_target(app, version, fault=fault)
    evs = make_evaluators(cfg, provider, judge_model, skip or set())
    prices, cap = PriceBook(), (cfg.get("cost_budget") or {}).get("max_cost_per_run_usd")
    cost, t0, pv = 0.0, time.time(), None
    warnings: list[str] = []
    live0 = getattr(provider, "live_calls", 0)
    scores: dict[str, dict[str, float]] = {e.name: {} for e in evs}
    missing = dict.fromkeys(scores, 0)
    outputs: dict[str, str] = {}
    for ex in examples:
        req, extra = target(ex)
        pv = req.meta.prompt_version
        r = await provider.complete(req, model)
        c = prices.cost(model, r.usage) or 0.0
        cost += c
        if cap is not None and cost > cap:
            raise CostBudgetExceeded(f"eval cost ${cost:.3f} exceeded cap ${cap}")
        out = {"answer": r.text, "latency_ms": r.latency_ms, "cost_usd": c, **extra}
        outputs[ex["id"]] = r.text
        for e in evs:
            es = await e.evaluate(ex, out)
            if es.score is None:
                missing[e.name] += 1
            else:
                scores[e.name][ex["id"]] = es.score
    has_llm_judge = any(not isinstance(e, Deterministic) for e in evs)
    if has_llm_judge and family(judge_model) == family(model):
        warnings.append(f"judge and generator share the family '{family(model)}': self-preference risk")
    warnings += [f"{k}: {n} example(s) had no usable score" for k, n in missing.items() if n]
    if baseline is None and use_baseline:
        baseline = load_baseline(app)
    if baseline and baseline.get("model") != model:
        warnings.append(f"baseline was recorded with model {baseline.get('model')}")
    th = {e["name"]: e["threshold"] for e in cfg["evaluators"] if e.get("threshold") is not None}
    # Judge / RAGAS metrics gate only once calibrated (set gating: true explicitly).
    gating = {e["name"] for e in cfg["evaluators"] if e.get("gating", e["type"] == "deterministic")}
    gcfg = GateConfig(**cfg.get("gate", {}))
    if limit:
        gcfg.min_examples = min(gcfg.min_examples, limit)
    gate = decide(scores, baseline["scores"] if baseline else None, gcfg, th, gating)
    primary = next((e.name for e in evs if e.name in gating), None)
    worst = sorted(scores[primary].items(), key=lambda kv: kv[1])[:5] if primary else []
    run = {"app": app, "model": model, "judge": judge_model if has_llm_judge else None, "prompt_version": pv,
           "dataset_version": dsv, "n": len(examples), "scores": scores, "outputs": outputs, "missing": missing,
           "cost_usd": cost, "live_calls": getattr(provider, "live_calls", 0) - live0, "warnings": warnings,
           "created_at": t0, "worst": [{"id": i, "score": v, "output": outputs[i]} for i, v in worst]}
    return run, gate


def update_baseline(run: dict[str, Any]) -> Path:
    """Store per-example scores; reviewers see the diff in the pull request."""
    p = baseline_path(run["app"])
    p.parent.mkdir(parents=True, exist_ok=True)
    keep = {k: run[k] for k in ("app", "model", "judge", "prompt_version", "dataset_version", "scores")}
    p.write_text(json.dumps(keep, indent=1, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    return p


def persist(run: dict[str, Any], gate: GateResult, store: Any) -> str:
    """Write the run to the platform database."""
    from llmlens.ingest.models import EvalDataset, EvalResult, EvalRun

    rid = uuid.uuid4().hex[:16]
    with store.session.begin() as db:
        if not db.query(EvalDataset).filter_by(app_id=run["app"], version=run["dataset_version"]).first():
            db.add(EvalDataset(app_id=run["app"], version=run["dataset_version"], n=run["n"]))
        db.add(EvalRun(id=rid, app_id=run["app"], dataset_version=run["dataset_version"],
                       config={k: run[k] for k in ("model", "judge", "prompt_version", "cost_usd", "live_calls", "warnings")},
                       aggregates={m.metric: {"mean": m.candidate, "ci": list(m.candidate_ci)} for m in gate.metrics},
                       gate=gate.model_dump(), created_at=run["created_at"]))
        for ex_id, out in run["outputs"].items():
            db.add(EvalResult(run_id=rid, example_id=ex_id, output=out[:4000],
                              scores={m: s[ex_id] for m, s in run["scores"].items() if ex_id in s}))
    return rid
