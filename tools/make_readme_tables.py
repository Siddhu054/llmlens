"""Fill README/EVALUATION tables from bench/results/*.json. Numbers are never typed by hand."""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "bench" / "results"


def load(name: str) -> Any:
    p = RES / f"{name}.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def pc(x: float | None) -> str:
    return "–" if x is None else f"{100 * x:.1f}%"


def sg(x: float) -> str:
    return f"{x:+.3f}"


def md(head: list[str], rows: list[list[str]]) -> str:
    return "\n".join(["| " + " | ".join(head) + " |", "|" + "---|" * len(head), *("| " + " | ".join(r) + " |" for r in rows)])


def config_rows(table: dict[str, Any], w: str) -> str:
    rows = []
    for c, t in table.items():
        r = t[w]
        base = "dq" not in r
        rows.append([c, f"{r['quality']:.3f} [{r['lo']:.3f}, {r['hi']:.3f}]", "–" if base else f"{sg(r['dq'])} [{sg(r['dq_lo'])}, {sg(r['dq_hi'])}]",
                     "–" if base else pc(r["cost_saving"]), f"{r['p50'] / 1000:.2f} s", f"{r['p95'] / 1000:.2f} s", pc(r["hit_rate"]) if c[:2] in ("C5", "C6") else "–",
                     pc(r["false_hit_rate"]) if c[:2] in ("C5", "C6") else "–", pc(r["escalation"]) if c[:2] == "C4" else "–", pc(r["share_cheap"])])
    return md(["Config", "Quality [95% CI]", "Δ vs strong (paired) [95% CI]", "Cost saved vs strong", "p50", "p95", "Cache hits", "False hits / semantic hits", "Escalated", "Cheap share of calls"], rows)


def blocks() -> dict[str, str]:
    out: dict[str, str] = {}
    if s := load("summary"):
        out["main"] = config_rows(s["table"], "all")
        for w, n in (("W1", "DocsQA, token F1"), ("W2", "TicketTriage, field F1"), ("W3", "Summarizer, ROUGE-L")):
            out[w] = f"**{w} ({n}), n = {s['table']['C0_strong'][w]['n']} requests**\n\n" + config_rows(s["table"], w)
        out["meta"] = (f"Run {s['created']}. Strong `{s['strong']}`, cheap `{s['cheap']}`. Requests: {s['sizes']}. τ = {s['tau']}, θ = {s['theta']}, "
                       f"cascade log-probability threshold = {s['cascade_logprob']}. Pareto frontier (pooled): {', '.join(s['pareto_front'])}.")
    if r := load("router"):
        out["router"] = (f"Selected on validation AUC: **{r['selected']}**. n train/val/test = {r['n']}. Base rate of \"cheap is sufficient\": train {pc(r['base_rate_cheap_ok']['train'])}, "
                         f"test {pc(r['base_rate_cheap_ok']['test'])}. Accuracy on test at τ: {pc(r['test_accuracy_at_tau'])}.\n\n"
                         + md(["Variant", "val AUC", "test AUC", "val Brier", "test Brier"], [[k, f"{v['val_auc']:.3f}", f"{v['test_auc']:.3f}", f"{v['val_brier']:.3f}", f"{v['test_brier']:.3f}"] for k, v in r["variants"].items()])
                         + "\n\nCalibration of P(cheap sufficient) on test:\n\n" + md(["Predicted bin", "n", "Mean predicted", "Actual"], [[b["bin"], str(b["n"]), f"{b['pred']:.2f}", f"{b['actual']:.2f}"] for b in r["calibration"]])
                         + "\n\nτ sweep on test:\n\n" + md(["τ", "Quality (macro)", "Cost / 1k", "Cheap share"], [[str(x["tau"]), f"{x['quality']:.3f}", f"${x['cost']:.3f}", pc(x["share_cheap"])] for x in r["test_sweep"]]))
    if c := load("cascade"):
        out["cascade"] = md(["min avg logprob", "Val quality (macro)", "Val cost / 1k", "Escalation"], [[str(x["min_avg_logprob"]), f"{x['quality']:.3f}", f"${x['cost']:.3f}", pc(x["escalation"])] for x in c["sweep"]]) + f"\n\nChosen on validation: {c['chosen']}."
    if c := load("cache_sweep"):
        t = c["test_at_theta"]
        out["cache"] = (f"{c['n']} labelled Quora pairs, half validation, half test. Target false-hit rate {pc(c['target_false_hit_rate'])}: **{'met' if c['target_met_on_val'] else 'not met at any θ with ≥ 20 hits'}** on validation. "
                        f"θ = {c['theta']}; on test: false-hit rate {pc(t['false_hit_rate'])}, recall of duplicates {pc(t['hit_rate_on_duplicates'])}, {t['hits']} hits.\n\n"
                        + md(["θ", "Duplicates hit (test)", "False-hit rate (test)", "Hits"], [[f"{x['theta']:.2f}", pc(x["hit_rate_on_duplicates"]), pc(x["false_hit_rate"]), str(x["hits"])] for x in c["test"]]))
    for k in ("ablations", "prompt_versions"):
        if a := load(k):
            out[k] = "\n\n".join(f"**{app}**\n\n" + md(["Variant", "Quality", "Δ [95% CI]", "Cost saved", "p50"], [[n, f"{v['quality']:.3f}", f"{sg(v['dq'])} [{sg(v['dq_lo'])}, {sg(v['dq_hi'])}]", pc(v["cost_saving"]), f"{v['p50'] / 1000:.2f} s"] for n, v in t.items()]) for app, t in a.items())
    if m := load("models"):
        out["models"] = "\n\n".join(f"**{app}**\n\n" + md(["Model", "Quality [95% CI]", "Cost / 1k", "p50", "p95", "n"], [[f"`{n}`", f"{t[app]['quality']:.3f} [{t[app]['lo']:.3f}, {t[app]['hi']:.3f}]", f"${t[app]['cost_per_1k']:.3f}", f"{t[app]['p50'] / 1000:.2f} s", f"{t[app]['p95'] / 1000:.2f} s", str(t[app]["n"])] for n, t in m.items() if app in t]) for app in next(iter(m.values())))
    if f := load("faults"):
        out["faults"] = (md(["Fault", "App", "Detected", "Median time to detect", "Max", "First alert names the right cause", "Alerts on other apps"],
                            [[r["fault"], r["app"], f"{r['detected']}/{r['runs']}", "–" if r["median_ttd_min"] is None else f"{r['median_ttd_min']:.0f} min", "–" if r["max_ttd_min"] is None else f"{r['max_ttd_min']:.0f} min", f"{r['first_alert_correct']}/{r['runs']}", str(r["alerts_on_other_apps"])] for r in f["cases"]])
                         + f"\n\nFalse alarms: {sum(r['false_alarms_before'] for r in f['cases'])} during pre-fault warm-up; {sum(q['alerts'] for q in f['stationary'])} in {f['stationary_app_hours']:.0f} app-hours of stationary traffic ({f['false_alarms_per_app_day']:.2f} per app-day). {f['note']}.")
    if x := load("load"):
        rows = [[k, n, f"{v['rps']:.0f}", f"{v['overhead_p50_ms']:.1f} ms", f"{v['overhead_p95_ms']:.1f} ms"] for k in ("tracing_off", "tracing_on") for n, v in x[k].items()]
        out["load"] = md(["Tracing", "Scenario", "Requests/s", "Overhead p50", "Overhead p95"], rows) + f"\n\nMock provider latency {x['mock_latency_ms']} ms; {x['note']}."
    if g := load("gate_validation"):
        out["gate"] = (md(["Change", "Expected", "Gate", "Largest drop"], [[r["case"], r["expected"], r["verdict"], r["worst"]] for r in g["real"]])
                       + "\n\nRepeated paired bootstrap resamples of one run (real per-example scores, token F1 only):\n\n" + md(["Case", "n per run", "Runs", "Gate failed"], [[r["case"], str(r["n"]), str(r["runs"]), pc(r["fail_rate"])] for r in g["resampled"]]))
    if r := load("ragas"):
        def mean(v: dict[str, Any]) -> str:
            if v["mean"] is None:
                return "–"
            # Every scored example at exactly 0 is the signature of a judge that failed without raising.
            return f"{v['mean']:.3f}" + (" (all zero: suspect, see note)" if v["mean"] == 0 and v["scored"] >= 3 else "")

        rows = [[m, f"{v['scored']} / {v['of']}", mean(v),
                 ", ".join(f"{k} ×{n}" for k, n in v["no_score_reasons"].items()) or "–"] for m, v in r["metrics"].items()]
        out["ragas"] = (f"Run {r['created']}: judge `{r['judge']}` on answers from `{r['generator']}`, {r['examples']} "
                        f"({r['seconds'] // 60} min on CPU, {r['live_calls']} new judge calls). Token F1 on the same examples: {r['token_f1_mean']:.3f}.\n\n"
                        + md(["Metric", "Scored", "Mean of scored", "Why the rest have no score"], rows)
                        + "\n\nWith this few examples the means say almost nothing; the useful number is how often the judge produced a usable score. "
                        "A metric that is exactly 0 on every example, while token F1 shows some answers are right, most likely means the judge "
                        "produced nothing RAGAS could check (for faithfulness: no statements), which RAGAS reports as 0 instead of an error.")
    p = ROOT / "evals/reports/calibration.json"
    if p.exists():
        c = json.loads(p.read_text(encoding="utf-8"))
        a = c["agreement"]
        vb = c["verbosity_bias_wrong_answers"]
        pw, sp = c["pairwise"], c.get("self_preference", {})
        pair = ("**not measurable: the judge gave no parseable pairwise verdict**" if not pw["n"] else
                f"n = {pw['n']}; first slot preferred in both orders {pc(pw['first_bias_rate'])}, second slot {pc(pw['second_bias_rate'])}, inconsistent {pc(pw['inconsistent_rate'])}, correct winner {pc(pw['correct_winner_rate'])}")
        verb = (f"**too few parseable pairs to say anything (n = {vb['n']})**" if vb["n"] < 10 else f"wrong answers flipped to correct by padding {pc(vb.get('flip_up_rate'))} (n = {vb['n']})")
        h = c["human_agreement"]
        if isinstance(h, dict):
            c["human_agreement"] = (f"{h['n']} parseable verdicts on human-graded answers ({h['unparseable']} unparseable), accuracy {h.get('accuracy', 0):.3f}, "
                                    f"**κ = {h.get('kappa', 0):.3f}** (threshold {h.get('kappa_min')}), confusion {h.get('confusion')}")
        pref = f"judge-minus-F1 gap on its own outputs vs the strong model's {sp['gap']:+.3f} (n = {sp['n_same']:.0f} and {sp['n_other']:.0f})" if "gap" in sp else "not measured"
        out["judge"] = (f"Judge `{c['judge']}`; labels: {c['label_source']}. {a['n']} parseable verdicts, {a['unparseable']} unparseable. Accuracy {a.get('accuracy', 0):.3f}, **κ = {a.get('kappa', 0):.3f}** "
                        f"(threshold {a.get('kappa_min')}), so the judge is **{'trusted' if c['trusted_for_gating'] else 'not trusted for gating'}**. Confusion: {a.get('confusion')}.\n\n"
                        f"- Position bias: {pair}.\n- Verbosity bias: {verb}.\n- Self-preference: {pref}.\n- Human agreement: {c['human_agreement']}.")
    return out


def main() -> None:
    b = blocks()
    for f in (ROOT / "README.md", ROOT / "docs" / "EVALUATION.md"):
        if not f.exists():
            continue
        t = f.read_text(encoding="utf-8")
        for k in set(re.findall(r"<!-- table:(\w+) -->", t)):
            body = b.get(k, "_Not run yet._")
            t = re.sub(rf"<!-- table:{k} -->.*?<!-- /table -->", lambda m, k=k, body=body: f"<!-- table:{k} -->\n{body}\n<!-- /table -->", t, flags=re.S)
        f.write_text(t, encoding="utf-8", newline="\n")
        print("updated", f.name)


if __name__ == "__main__":
    main()
