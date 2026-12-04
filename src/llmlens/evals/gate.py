"""Statistical regression gate."""
from __future__ import annotations

from pydantic import BaseModel, Field

from llmlens.evals.stats import bootstrap_diff, bootstrap_mean, mcnemar, paired_effect_size


class GateConfig(BaseModel):
    max_regression: float = 0.03
    confidence: float = 0.95
    min_examples: int = 60
    fail_on_any_threshold_violation: bool = True


class MetricResult(BaseModel):
    metric: str
    n: int
    candidate: float
    candidate_ci: tuple[float, float]
    baseline: float | None = None
    diff: float | None = None
    diff_ci: tuple[float, float] | None = None
    effect_size: float | None = None
    p_mcnemar: float | None = None
    threshold: float | None = None
    gating: bool = True
    status: str = "pass"  # pass | fail | insufficient | no-baseline | info
    reason: str = ""


class GateResult(BaseModel):
    passed: bool
    metrics: list[MetricResult] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)


def _compare(r: MetricResult, base: dict[str, float], scores: dict[str, float], cfg: GateConfig) -> None:
    ids = sorted(set(base) & set(scores))
    if len(ids) < cfg.min_examples:
        r.status, r.reason = "insufficient", f"only {len(ids)} examples shared with baseline"
        return
    b, c = [base[i] for i in ids], [scores[i] for i in ids]
    d = bootstrap_diff(b, c, cfg.confidence)
    r.baseline, r.diff, r.diff_ci = sum(b) / len(b), d.mean, (d.lo, d.hi)
    r.effect_size = paired_effect_size(b, c)
    if set(b) | set(c) <= {0.0, 1.0}:
        r.p_mcnemar = mcnemar([int(x) for x in b], [int(x) for x in c])
    if -d.hi > cfg.max_regression:
        r.status = "fail"
        r.reason = f"drop is credibly above {cfg.max_regression} (CI of drop [{-d.hi:.3f}, {-d.lo:.3f}])"


def decide(candidate: dict[str, dict[str, float]], baseline: dict[str, dict[str, float]] | None, cfg: GateConfig,
           thresholds: dict[str, float] | None = None, gating: set[str] | None = None) -> GateResult:
    """``candidate[metric][example_id] -> score``. Fails closed when there are too few examples.

    Fails if the *lower* confidence bound of the drop is above ``max_regression`` (the drop is
    credibly larger than allowed), or a hard threshold is violated.
    """
    out: list[MetricResult] = []
    notes: list[str] = []
    passed = True
    for m, scores in candidate.items():
        on = gating is None or m in gating
        ci = bootstrap_mean(list(scores.values()), cfg.confidence)
        t = (thresholds or {}).get(m)
        r = MetricResult(metric=m, n=ci.n, candidate=ci.mean if ci.n else 0.0, threshold=t, gating=on,
                         candidate_ci=(ci.lo, ci.hi) if ci.n else (0.0, 0.0))
        if ci.n < cfg.min_examples:
            r.status, r.reason = "insufficient", f"{ci.n} < {cfg.min_examples} examples"
        else:
            if base := (baseline or {}).get(m):
                _compare(r, base, scores, cfg)
            else:
                r.status, r.reason = "no-baseline", "no stored baseline"
            if t is not None and ci.mean < t and cfg.fail_on_any_threshold_violation:
                extra = r.reason + "; " if r.status == "fail" else ""
                r.status, r.reason = "fail", f"{extra}mean {ci.mean:.3f} < threshold {t}"
        if not on:
            r.status, r.reason = "info", (r.reason + " (not gating)").strip()
        elif r.status in ("fail", "insufficient"):
            passed = False
        elif r.status == "no-baseline":
            notes.append(f"{m}: no baseline yet; run `llmlens baseline update`")
        out.append(r)
    if baseline:
        missing = sorted(m for m in baseline if m not in candidate and (gating is None or m in gating))
        if missing:  # dropping a metric must not be a way to pass
            passed = False
            notes.append(f"metrics in the baseline but not in this run: {missing}")
    if not any(m.gating for m in out):
        passed = False
        notes.append("no gating metric was evaluated")
    return GateResult(passed=passed, metrics=out, notes=notes)
