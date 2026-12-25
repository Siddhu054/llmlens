"""RAGAS on a small DocsQA subset with the local judge model. Reports how many scores came back, not only their mean.

    python tools/ragas_subset.py [--n 10] [--mode auto|replay]

Small judges often fail RAGAS's structured-output prompts; those examples count as "no score", never as zero.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


async def main(n: int, mode: str) -> dict[str, Any]:
    from llmlens.cli import provider
    from llmlens.config import get_settings
    from llmlens.evals.evaluators import ragas_eval
    from llmlens.evals.runner import load_config, run_eval

    s = get_settings()
    metrics = [e["name"] for e in load_config("docsqa")["evaluators"] if e["type"] == "ragas"]
    errs: dict[str, dict[str, int]] = {m: {} for m in metrics}
    orig = ragas_eval.RagasEvaluator.evaluate

    async def evaluate(self: Any, example: dict[str, Any], output: dict[str, Any]) -> Any:
        r = await orig(self, example, output)
        if r.score is None:  # keep the reason the score is missing (usually an unparseable judge reply)
            k = (r.rationale or "NaN score").split(":")[0]
            errs[self.name][k] = errs[self.name].get(k, 0) + 1
        return r

    ragas_eval.RagasEvaluator.evaluate = evaluate  # type: ignore[method-assign]
    t0 = time.time()
    run, _ = await run_eval("docsqa", provider("docsqa", mode), limit=n, skip={"judge"}, use_baseline=False)
    out: dict[str, Any] = {"created": time.strftime("%Y-%m-%d %H:%M:%S"), "judge": s.model_judge, "generator": s.model_strong,
                           "n_examples": run["n"], "examples": f"first {run['n']} of evals/docsqa/dataset.jsonl",
                           "seconds": round(time.time() - t0), "live_calls": run["live_calls"], "metrics": {}}
    for m in metrics:
        got = list(run["scores"].get(m, {}).values())
        out["metrics"][m] = {"scored": len(got), "of": run["n"], "mean": sum(got) / len(got) if got else None,
                             "no_score_reasons": errs[m]}
    out["token_f1_mean"] = sum(run["scores"]["token_f1"].values()) / max(1, len(run["scores"]["token_f1"]))
    p = ROOT / "bench" / "results" / "ragas.json"
    p.write_text(json.dumps(out, indent=1), encoding="utf-8", newline="\n")
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--mode", default="auto")
    a = ap.parse_args()
    print(json.dumps(asyncio.run(main(a.n, a.mode)), indent=1))
