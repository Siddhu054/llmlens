"""Experiment 9: does the gate fail on real regressions and pass on harmless changes?"""
from __future__ import annotations

from typing import Any

import numpy as np

from llmlens.bench.runner import CASSETTE, save
from llmlens.config import ROOT, get_settings
from llmlens.evals.gate import GateConfig, decide
from llmlens.evals.record_replay import RecordReplayProvider
from llmlens.evals.runner import load_config, run_eval


async def main(mode: str = "auto") -> dict[str, Any]:
    s = get_settings()
    inner = RecordReplayProvider(None, CASSETTE, "replay")
    from llmlens.gateway.providers import MultiProvider

    if mode == "auto":
        inner = RecordReplayProvider(MultiProvider(), CASSETTE, "auto")
    prov = RecordReplayProvider(inner, ROOT / "evals/cassettes/docsqa.jsonl", "auto" if mode == "auto" else "replay")

    async def go(**kw: Any) -> Any:
        return await run_eval("docsqa", prov, model=s.model_strong, skip={"judge", "ragas"}, limit=72, use_baseline=False, **kw)

    base, _ = await go()
    real, runs = [], {}
    for case, exp, kw in (("no-op (same prompt)", "pass", {}), ("prompt v2 (shorter, same contract)", "see table", {"version": "v2"}),
                          ("prompt v3-degraded", "fail", {"version": "v3-degraded"}), ("broken retrieval", "fail", {"fault": "broken_retrieval"})):
        r, g = await go(baseline=base, **kw)
        runs[case] = r
        w = min((m for m in g.metrics if m.diff is not None), key=lambda m: m.diff)  # type: ignore[arg-type,return-value]
        real.append({"case": case, "expected": exp, "verdict": "pass" if g.passed else "fail", "worst": f"{w.metric} {w.diff:+.3f} [{w.diff_ci[0]:+.3f}, {w.diff_ci[1]:+.3f}]"})  # type: ignore[index]
    # Repeated runs on random subsets. Noise case: permute which arm each example's small jitter goes to.
    rng, cfg = np.random.default_rng(0), GateConfig(**load_config("docsqa")["gate"])
    ids = list(base["scores"]["token_f1"])
    res = []
    for case, cand in (("noise: 5% of answers randomly re-scored", None), ("prompt v3-degraded", runs["prompt v3-degraded"]), ("broken retrieval", runs["broken retrieval"])):
        for n in (60,):
            fails = 0
            for _ in range(200):
                sub = list(rng.choice(ids, n, replace=False))
                b = {"token_f1": {i: base["scores"]["token_f1"][i] for i in sub}}
                if cand is None:
                    c = dict(b["token_f1"])
                    for i in rng.choice(sub, max(1, n // 20), replace=False):
                        c[i] = float(rng.choice(list(b["token_f1"].values())))
                else:
                    c = {i: cand["scores"]["token_f1"][i] for i in sub}
                fails += not decide({"token_f1": c}, b, cfg).passed
            res.append({"case": case, "n": n, "runs": 200, "fail_rate": fails / 200})
    out = {"real": real, "resampled": res}
    save("gate_validation", out, ROOT / "bench" / "runs" / "gate_validation")
    return out
