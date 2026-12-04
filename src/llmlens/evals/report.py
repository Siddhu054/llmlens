"""Markdown/HTML reports and MLflow logging."""
from __future__ import annotations

import html
import json
import logging
from pathlib import Path
from typing import Any

from llmlens.evals.gate import GateResult

log = logging.getLogger("llmlens.evals")


def _f(x: float | None) -> str:
    return "–" if x is None else f"{x:.3f}"


def markdown(run: dict[str, Any], gate: GateResult) -> str:
    lines = [
        f"### {'✅' if gate.passed else '❌'} Eval gate: `{run['app']}` {'passed' if gate.passed else 'FAILED'}", "",
        f"dataset `{run['dataset_version']}` · {run['n']} examples · model `{run['model']}` · judge "
        f"`{run.get('judge') or 'none'}` · prompt `{run.get('prompt_version')}` · live LLM calls {run['live_calls']} · "
        f"run cost at configured prices ${run['cost_usd']:.4f}", "",
        "| Metric | n | Baseline | Candidate (CI) | Diff | CI of diff | Effect d | Result |",
        "|---|---|---|---|---|---|---|---|"]
    for m in gate.metrics:
        dci = f"[{m.diff_ci[0]:+.3f}, {m.diff_ci[1]:+.3f}]" if m.diff_ci else "–"
        diff = "–" if m.diff is None else f"{m.diff:+.3f}"
        lines.append(f"| {m.metric} | {m.n} | {_f(m.baseline)} | {_f(m.candidate)} [{m.candidate_ci[0]:.3f}, "
                     f"{m.candidate_ci[1]:.3f}] | {diff} | {dci} | {_f(m.effect_size)} | "
                     f"{m.status}{': ' + m.reason if m.reason else ''} |")
    lines += [""] + [f"> {n}" for n in gate.notes + run.get("warnings", [])]
    if worst := run.get("worst"):
        lines += ["", "<details><summary>Lowest-scoring examples</summary>", ""]
        lines += [f"- `{w['id']}` score {w['score']:.2f}: {w['output'][:160]!r}" for w in worst]
        lines += ["", "</details>"]
    return "\n".join(lines) + "\n"


def write(run: dict[str, Any], gate: GateResult, out: Path) -> Path:
    out.mkdir(parents=True, exist_ok=True)
    md = markdown(run, gate)
    (out / "report.md").write_text(md, encoding="utf-8", newline="\n")
    (out / "report.html").write_text(
        f"<!doctype html><meta charset=utf-8><title>LLMLens eval</title><pre>{html.escape(md)}</pre>", encoding="utf-8")
    (out / "run.json").write_text(json.dumps({**run, "gate": gate.model_dump()}, indent=1), encoding="utf-8")
    return out / "report.md"


def log_mlflow(run: dict[str, Any], gate: GateResult, out: Path, uri: str) -> bool:
    """Best effort: tracking problems must not change an eval verdict."""
    try:
        import mlflow

        mlflow.set_tracking_uri(uri)
        mlflow.set_experiment(f"llmlens-{run['app']}")
        with mlflow.start_run():
            mlflow.log_params({k: run[k] for k in ("model", "judge", "dataset_version", "prompt_version", "n")})
            mlflow.log_metrics({m.metric: m.candidate for m in gate.metrics}
                               | {"gate_passed": float(gate.passed), "cost_usd": run["cost_usd"]})
            mlflow.log_artifacts(str(out))
        return True
    except Exception as e:
        log.warning("MLflow logging skipped: %s", e)
        return False
