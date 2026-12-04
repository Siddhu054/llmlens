"""`llmlens` command line."""
from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path
from typing import Any

import typer

from llmlens.config import ROOT, get_settings

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

app = typer.Typer(no_args_is_help=True, add_completion=False)
eval_app, base_app, bench_app, prompts_app, db_app = (typer.Typer(no_args_is_help=True) for _ in range(5))
app.add_typer(eval_app, name="eval")
app.add_typer(base_app, name="baseline")
app.add_typer(bench_app, name="bench")
app.add_typer(prompts_app, name="prompts")
app.add_typer(db_app, name="db")
APPS = ["docsqa", "tickettriage", "summarizer"]


def provider(app_name: str, mode: str) -> Any:
    from llmlens.evals.record_replay import RecordReplayProvider
    from llmlens.gateway.providers import MultiProvider

    inner: Any = None if mode == "replay" else MultiProvider()
    if mode == "auto":  # reuse answers the benchmark already paid for
        from llmlens.bench.runner import CASSETTE

        inner = RecordReplayProvider(inner, CASSETTE, "auto")
    return RecordReplayProvider(inner, ROOT / "evals" / "cassettes" / f"{app_name}.jsonl", mode)  # type: ignore[arg-type]


def _run(app_name: str, mode: str, limit: int | None, version: str | None, judge: bool, ragas: bool, fault: str | None = None) -> Any:
    from llmlens.evals import report
    from llmlens.evals.runner import run_eval

    skip = ({"judge"} if not judge else set()) | ({"ragas"} if not ragas else set())
    run, gate = asyncio.run(run_eval(app_name, provider(app_name, mode), limit=limit, version=version, skip=skip, fault=fault))
    out = ROOT / "evals" / "reports" / app_name
    path = report.write(run, gate, out)
    typer.echo(path.read_text(encoding="utf-8"))
    return run, gate, out


@eval_app.command("run")
def eval_run(app_name: str = typer.Option("all", "--app"), mode: str = "auto", version: str | None = None, judge: bool = True,
             ragas: bool = False, fault: str | None = None, mlflow: bool = True, save_db: bool = False) -> None:
    """Full eval. Exit code 1 if any gate fails."""
    from llmlens.evals import report

    ok = True
    for a in APPS if app_name == "all" else [app_name]:
        run, gate, out = _run(a, mode, None, version, judge, ragas, fault)
        ok &= gate.passed
        if mlflow:
            report.log_mlflow(run, gate, out, get_settings().mlflow_tracking_uri)
        if save_db:
            from llmlens.evals.runner import persist
            from llmlens.ingest.store import SqlTraceStore

            persist(run, gate, SqlTraceStore())
    raise typer.Exit(0 if ok else 1)


@eval_app.command("smoke")
def eval_smoke(app_name: str = typer.Option("all", "--app"), mode: str = "replay", limit: int = 80, version: str | None = None, fault: str | None = None) -> None:
    """Deterministic subset for pull requests (replay only by default)."""
    ok, parts = True, []
    for a in APPS if app_name == "all" else [app_name]:
        _, gate, out = _run(a, mode, limit, version, False, False, fault)
        parts.append((out / "report.md").read_text(encoding="utf-8"))
        ok &= gate.passed
    (ROOT / "evals" / "reports" / "pr-comment.md").write_text("<!-- llmlens-eval -->\n" + "\n".join(parts), encoding="utf-8", newline="\n")
    raise typer.Exit(0 if ok else 1)


@eval_app.command("compare")
def eval_compare(app_name: str, a: str, b: str, mode: str = "auto") -> None:
    """Paired comparison of two prompt versions."""
    from llmlens.evals.report import markdown
    from llmlens.evals.runner import run_eval

    p = provider(app_name, mode)
    ra, _ = asyncio.run(run_eval(app_name, p, version=a, skip={"judge", "ragas"}, use_baseline=False))
    rb, gate = asyncio.run(run_eval(app_name, p, version=b, skip={"judge", "ragas"}, baseline=ra))
    typer.echo(markdown(rb, gate))


@base_app.command("update")
def baseline_update(app_name: str = typer.Option("all", "--app"), mode: str = "auto", reason: str = typer.Option(..., help="Why the baseline changes (goes in the PR)")) -> None:
    """Re-score and store the baseline. Commit the diff and get it reviewed."""
    from llmlens.evals.runner import run_eval, update_baseline

    for a in APPS if app_name == "all" else [app_name]:
        run, _ = asyncio.run(run_eval(a, provider(a, mode), skip={"judge", "ragas"}, use_baseline=False))
        typer.echo(f"{update_baseline(run)} ({reason})")


@app.command("calibrate-judge")
def calibrate(mode: str = "auto") -> None:
    """Judge agreement with human labels and bias checks."""
    from llmlens.evals.calibrate_run import main

    typer.echo(json.dumps(asyncio.run(main(mode)), indent=1))


@bench_app.command("record")
def bench_record(limit_s: float = 1e9) -> None:
    from llmlens.bench.runner import run

    typer.echo(asyncio.run(run("record", limit_s)))


@bench_app.command("run")
def bench_run(mode: str = "replay") -> None:
    from llmlens.bench.runner import run

    s = asyncio.run(run(mode))
    typer.echo(json.dumps({k: v for k, v in s.items() if k != "table"}, indent=1))


@bench_app.command("gate")
def bench_gate(mode: str = "auto") -> None:
    """Validate the regression gate on real degradations."""
    from llmlens.bench.gate_validation import main

    typer.echo(json.dumps(asyncio.run(main(mode)), indent=1))


@prompts_app.command("sync")
def prompts_sync(label: str | None = None) -> None:
    from llmlens.ingest.store import SqlTraceStore
    from llmlens.prompts.registry import PromptRegistry
    from llmlens.prompts.sync import sync

    typer.echo(sync(PromptRegistry(SqlTraceStore()), label=label))


@prompts_app.command("gate")
def prompts_gate(name: str, version: str, mode: str = "replay") -> None:
    """Run the eval gate on this exact version and record the verdict in the registry."""
    from llmlens.evals.runner import run_eval
    from llmlens.ingest.store import SqlTraceStore
    from llmlens.prompts.registry import PromptRegistry

    _, gate = asyncio.run(run_eval(name, provider(name, mode), version=version, skip={"judge", "ragas"}))
    PromptRegistry(SqlTraceStore()).mark_gate(name, version, gate.passed)
    typer.echo("passed" if gate.passed else "failed")
    raise typer.Exit(0 if gate.passed else 1)


@prompts_app.command("promote")
def prompts_promote(name: str, version: str, label: str = "prod") -> None:
    from llmlens.ingest.store import SqlTraceStore
    from llmlens.prompts.registry import PromptRegistry

    PromptRegistry(SqlTraceStore()).promote(name, version, label)


@prompts_app.command("diff")
def prompts_diff(name: str, a: str, b: str) -> None:
    import difflib

    from llmlens.prompts.sync import load_prompt

    x, y = load_prompt(name, a)[1], load_prompt(name, b)[1]
    typer.echo("\n".join(difflib.unified_diff(x.splitlines(), y.splitlines(), a, b, lineterm="")))


@db_app.command("init")
def db_init() -> None:
    """Apply Alembic migrations."""
    from alembic import command
    from alembic.config import Config

    cfg = Config(str(ROOT / "alembic.ini"))
    cfg.set_main_option("script_location", str(ROOT / "migrations"))
    command.upgrade(cfg, "head")


@app.command()
def simulate(faults: str = "", report: bool = False, seeds: int = 5, seed_demo: bool = False, live_url: str = "", seconds: float = 60, rps: float = 5) -> None:
    """Fault report (--report), demo data (--seed-demo), or live HTTP traffic (--live-url)."""
    sys.path.insert(0, str(ROOT))
    from tools import traffic_sim as ts

    if seed_demo:
        typer.echo(asyncio.run(ts.seed_demo(get_settings().database_url)))
    if live_url:
        typer.echo(asyncio.run(ts.live(live_url, seconds, rps, [f for f in faults.split(",") if f])))
    if report:
        r = asyncio.run(ts.fault_report(seeds))
        p = Path(ROOT / "bench" / "results" / "faults.json")
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(r, indent=1), encoding="utf-8", newline="\n")
        typer.echo(p)


if __name__ == "__main__":
    app()
