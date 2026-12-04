"""`llmlens bench run`: record real model outputs once, then evaluate every configuration on replay.

Latency in the tables = gateway overhead measured now + model latency measured when the call was
recorded. Sequential requests, no concurrency.
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np

from llmlens.bench import workloads as wl
from llmlens.bench.configs import CONFIGS, build
from llmlens.bench.pareto import frontier, plot
from llmlens.config import ROOT, get_settings
from llmlens.evals.record_replay import RecordReplayProvider
from llmlens.evals.stats import bootstrap_diff, bootstrap_mean
from llmlens.gateway.auth import AppPolicy
from llmlens.gateway.router.learned import LearnedRouter
from llmlens.gateway.tokens import OptimizeConfig, optimize
from llmlens.interfaces import Embedder, LLMRequest

CASSETTE = ROOT / "bench" / "cassettes" / "bench.jsonl"
RESULTS = ROOT / "bench" / "results"
SIZES = {"W1": 120, "W2": 33, "W3": 18}
MARGIN = 0.05
ABLATIONS = {"trim_context": OptimizeConfig(trim_context=True), "compact_prompt": OptimizeConfig(compact_prompt=True),
             "output_control": OptimizeConfig(output_control=True, max_output_tokens=16)}
ABLATION_APPS = ("docsqa",)  # the only app with context, filler instructions and short gold answers


def capped(req: LLMRequest) -> LLMRequest:
    """Same normalisation the pipeline applies, so cassette keys match."""
    return req.model_copy(update={"max_tokens": min(req.max_tokens or 2048, 2048)})


class Bench:
    def __init__(self, provider: RecordReplayProvider, emb: Embedder, strong: str, cheap: str, sizes: dict[str, int] | None = None,
                 extra: list[str] | None = None):
        self.p, self.emb, self.strong, self.cheap = provider, emb, strong, cheap
        self.sizes, self.extra = sizes or SIZES, extra or []
        self.retriever = wl.qa.Retriever.from_file(emb=emb)
        self.streams = {w: wl.stream(w, n, self.retriever) for w, n in self.sizes.items()}

    def request(self, app: str, ex: dict[str, Any], version: str | None = None) -> LLMRequest:
        return capped(wl.make_request(app, ex["input"], self.retriever, version))

    def plan(self) -> list[tuple[str, LLMRequest]]:
        """Every (model, request) any experiment can need, ordered so each model loads once."""
        from llmlens.bench.configs import OPT

        out: dict[tuple[str, str], tuple[str, LLMRequest]] = {}
        from llmlens.evals.record_replay import request_key

        def add(model: str, r: LLMRequest) -> None:
            out.setdefault((model, request_key(r, model)), (model, r))

        for model in (self.strong, self.cheap):
            for app in wl.PRIMARY:
                for ex in wl.load(app):
                    add(model, self.request(app, ex))
            for items in self.streams.values():
                for it in items:
                    add(model, capped(it.req))
                    add(model, capped(optimize(it.req, OPT)[0]))
        for app in ABLATION_APPS:
            for ex in wl.load(app, "test"):
                for cfg in ABLATIONS.values():
                    add(self.strong, capped(optimize(self.request(app, ex), cfg)[0]))
        for ex in wl.load("docsqa", "test"):
            for v in ("v2", "v3-degraded"):
                add(self.strong, self.request("docsqa", ex, v))
        for ex in wl.load("tickettriage", "test"):
            add(self.strong, self.request("tickettriage", ex, "v2"))
        for m in self.extra:
            for app in wl.PRIMARY:
                for ex in wl.load(app, "test"):
                    add(m, self.request(app, ex))
        order = [self.strong, self.cheap, *self.extra]
        return sorted(out.values(), key=lambda x: order.index(x[0]))

    async def models(self) -> dict[str, Any]:
        """Provider/model comparison on the same test examples."""
        from llmlens.gateway.pricing import PriceBook

        pb, out = PriceBook(), {}
        for m in (self.strong, self.cheap, *self.extra):
            out[m] = {}
            for app in wl.PRIMARY:
                q, cost, ms = [], [], []
                for ex in wl.load(app, "test"):
                    r = await self.p.complete(self.request(app, ex), m)
                    q.append(wl.score(app, ex, r.text))
                    cost.append(pb.cost(m, r.usage) or 0)
                    ms.append(r.latency_ms)
                i = bootstrap_mean(q)
                out[m][app] = {"quality": i.mean, "lo": i.lo, "hi": i.hi, "cost_per_1k": 1000 * float(np.mean(cost)), "p50": float(np.percentile(ms, 50)), "p95": float(np.percentile(ms, 95)), "n": i.n}
        return out

    async def record(self, limit_s: float = 1e9) -> dict[str, int]:
        plan, t0, done = self.plan(), time.time(), 0
        for i, (model, r) in enumerate(plan):
            if time.time() - t0 > limit_s:
                break
            await self.p.complete(r, model)
            done += 1
            if i % 50 == 0:
                print(f"record {i}/{len(plan)} live={self.p.live_calls} {time.time() - t0:.0f}s", flush=True)
        return {"planned": len(plan), "done": done, "live": self.p.live_calls}

    # ---- router ----
    async def pair_scores(self, split: str) -> list[dict[str, Any]]:
        out = []
        for app in wl.PRIMARY:
            for ex in wl.load(app, split):
                r = self.request(app, ex)
                s, c = await self.p.complete(r, self.strong), await self.p.complete(r, self.cheap)
                out.append({"app": app, "req": r, "s": wl.score(app, ex, s.text), "c": wl.score(app, ex, c.text), "strong": s, "cheap": c})
        return out

    async def train_router(self) -> tuple[LearnedRouter, dict[str, Any]]:
        from sklearn.metrics import brier_score_loss, roc_auc_score

        from llmlens.gateway.pricing import PriceBook

        tr, va, te = [await self.pair_scores(s) for s in ("train", "val", "test")]
        lab = lambda rows: [int(r["c"] >= r["s"] - MARGIN) for r in rows]  # noqa: E731
        y, info = lab(tr), {}
        variants: dict[str, LearnedRouter] = {}
        for name, emb, kind in (("logreg hand+emb", self.emb, "logreg"), ("logreg hand only", None, "logreg"), ("gb hand+emb", self.emb, "gb"), ("gb hand only", None, "gb")):
            r = LearnedRouter.train([x["req"] for x in tr], y, emb, self.strong, self.cheap, kind=kind)
            variants[name] = r
            pv, pt = r.proba([x["req"] for x in va]), r.proba([x["req"] for x in te])
            info[name] = {"val_auc": float(roc_auc_score(lab(va), pv)), "test_auc": float(roc_auc_score(lab(te), pt)),
                          "val_brier": float(brier_score_loss(lab(va), pv)), "test_brier": float(brier_score_loss(lab(te), pt)),
                          "test_acc@0.5": float(np.mean((pt >= 0.5) == np.array(lab(te))))}
        best = max(info, key=lambda k: info[k]["val_auc"])  # chosen on validation only
        router, prices = variants[best], PriceBook()

        def sweep(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
            p = router.proba([x["req"] for x in rows])
            # Macro average over apps, so the largest dataset does not dominate.
            out = []
            for tau in np.round(np.arange(0.0, 1.06, 0.05), 2):
                q, cost = {}, {}
                for app in wl.PRIMARY:
                    ix = [i for i, x in enumerate(rows) if x["app"] == app]
                    q[app] = float(np.mean([rows[i]["c"] if p[i] >= tau else rows[i]["s"] for i in ix]))
                    cost[app] = float(np.mean([prices.cost(*((self.cheap, rows[i]["cheap"].usage) if p[i] >= tau else (self.strong, rows[i]["strong"].usage))) for i in ix]))  # type: ignore[misc]
                out.append({"tau": float(tau), "quality": float(np.mean(list(q.values()))), "cost": 1000 * float(np.mean(list(cost.values()))),
                            "share_cheap": float(np.mean(p >= tau)), "per_app": q})
            return out

        sv = sweep(va)
        base = sv[-1]["quality"]  # tau 1.05: everything goes to the strong model
        ok = [s for s in sv if s["quality"] >= base - 0.02]
        chosen = min(ok, key=lambda s: s["cost"])
        router.tau = chosen["tau"]
        pt, yt = router.proba([x["req"] for x in te]), np.array(lab(te))
        bins = []
        for lo in np.arange(0, 1, 0.2):
            m = (pt >= lo) & (pt < lo + 0.2 + 1e-9)
            if m.any():
                bins.append({"bin": f"{lo:.1f}-{lo + 0.2:.1f}", "n": int(m.sum()), "pred": float(pt[m].mean()), "actual": float(yt[m].mean())})
        return router, {"variants": info, "selected": best, "tau": router.tau, "rule": "cheapest tau with validation quality drop <= 0.02 vs strong",
                        "val_sweep": sv, "test_sweep": sweep(te), "calibration": bins, "n": {"train": len(tr), "val": len(va), "test": len(te)},
                        "test_accuracy_at_tau": float(np.mean((pt >= router.tau) == (yt == 1))),
                        "base_rate_cheap_ok": {"train": float(np.mean(y)), "test": float(np.mean(yt))}}

    # ---- cascade threshold on validation ----
    async def tune_cascade(self) -> dict[str, Any]:
        from llmlens.bench.configs import load_yaml
        from llmlens.gateway.pricing import PriceBook
        from llmlens.gateway.router.cascade import CascadeRouter

        rows, pb, out = await self.pair_scores("val"), PriceBook(), []
        for thr in (None, -1.0, -0.5, -0.35, -0.25, -0.15, -0.1, -0.05):
            cr = CascadeRouter(self.strong, self.cheap, {**load_yaml("routing.yaml")["cascade"], "min_avg_logprob": thr})
            q: dict[str, list[float]] = {}
            cost: dict[str, list[float]] = {}
            esc = 0
            for x in rows:
                e = cr.escalate_reason(x["req"], x["cheap"]) is not None
                esc += e
                q.setdefault(x["app"], []).append(x["s"] if e else x["c"])
                cost.setdefault(x["app"], []).append(pb.cost(self.cheap, x["cheap"].usage) + (pb.cost(self.strong, x["strong"].usage) if e else 0))  # type: ignore[operator]
            out.append({"min_avg_logprob": thr, "quality": float(np.mean([np.mean(v) for v in q.values()])),
                        "cost": 1000 * float(np.mean([np.mean(v) for v in cost.values()])), "escalation": esc / len(rows)})
        strong_q = float(np.mean([np.mean([x["s"] for x in rows if x["app"] == a]) for a in wl.PRIMARY]))
        ok = [o for o in out if o["quality"] >= strong_q - 0.02] or [max(out, key=lambda o: o["quality"])]
        return {"sweep": out, "chosen": min(ok, key=lambda o: o["cost"])["min_avg_logprob"]}

    # ---- configurations ----
    async def run_config(self, name: str, w: str, router: LearnedRouter, theta: float, cascade: dict[str, Any]) -> dict[str, Any]:
        pl = build(name, self.p, self.strong, self.cheap, router, self.emb, theta, cascade)
        app = AppPolicy(app_id=wl.W[w], models=["*"], cache={} if w != "W2" else {"semantic": False})
        by_q = {it.query: it.ex["id"] for it in self.streams[w]}
        rows = []
        for it in self.streams[w]:
            r = await pl.handle(it.req, app)
            false_hit = None
            if r.cache == "semantic":
                src = (r.cached_query or "").removeprefix("Question: ")
                false_hit = by_q.get(src) != it.ex["id"]
            rows.append({"id": it.ex["id"], "q": wl.score(it.app, it.ex, r.response.text), "cost": r.cost_usd if r.cache == "miss" else 0.0,
                         "ms": r.latency_ms, "ttft": r.latency_ms if r.cache != "miss" else r.overhead_ms + r.response.ttft_ms, "overhead": r.overhead_ms,
                         "cache": r.cache, "escalated": r.escalated, "wasted": r.wasted_cost_usd, "cheap": r.cache == "miss" and r.response.model == self.cheap, "false_hit": false_hit})
        return {"rows": rows}

    @staticmethod
    def summarize(rows: list[dict[str, Any]], base: list[dict[str, Any]] | None) -> dict[str, Any]:
        n = len(rows)
        q = bootstrap_mean([r["q"] for r in rows])
        ms = [r["ms"] for r in rows]
        miss = [r for r in rows if r["cache"] == "miss"]
        sem = [r for r in rows if r["cache"] == "semantic"]
        out = {"n": n, "quality": q.mean, "lo": q.lo, "hi": q.hi, "cost_per_1k": 1000 * sum(r["cost"] for r in rows) / n,
               "p50": float(np.percentile(ms, 50)), "p95": float(np.percentile(ms, 95)), "p99": float(np.percentile(ms, 99)),
               "ttft_p50": float(np.percentile([r["ttft"] for r in rows], 50)), "overhead_p50": float(np.percentile([r["overhead"] for r in rows], 50)),
               "hit_rate": 1 - len(miss) / n, "exact_hits": sum(r["cache"] == "exact" for r in rows) / n, "semantic_hits": len(sem) / n,
               "false_hits": sum(bool(r["false_hit"]) for r in sem), "false_hit_rate": sum(bool(r["false_hit"]) for r in sem) / len(sem) if sem else None,
               "share_cheap": sum(r["cheap"] for r in miss) / len(miss) if miss else 0.0, "escalation": sum(r["escalated"] for r in rows) / n,
               "wasted_cost_share": sum(r["wasted"] for r in rows) / (sum(r["cost"] for r in rows) or 1)}
        if base:
            d = bootstrap_diff([r["q"] for r in base], [r["q"] for r in rows])
            out |= {"dq": d.mean, "dq_lo": d.lo, "dq_hi": d.hi, "worse_share": float(np.mean([r["q"] < b["q"] - 1e-9 for r, b in zip(rows, base, strict=True)])),
                    "cost_saving": 1 - sum(r["cost"] for r in rows) / sum(b["cost"] for b in base), "p50_change": out["p50"] / float(np.percentile([b["ms"] for b in base], 50)) - 1}
        return out

    async def main_table(self, router: LearnedRouter, theta: float, cascade: dict[str, Any]) -> dict[str, Any]:
        res: dict[str, Any] = {}
        base: dict[str, Any] = {}
        for c in CONFIGS:
            rows = {w: (await self.run_config(c, w, router, theta, cascade))["rows"] for w in self.streams}
            if c == "C0_strong":
                base = rows
            res[c] = {w: self.summarize(r, None if c == "C0_strong" else base[w]) for w, r in rows.items()}
            allr, allb = [x for r in rows.values() for x in r], [x for r in base.values() for x in r]
            res[c]["all"] = self.summarize(allr, None if c == "C0_strong" else allb)
            print(c, {k: round(v, 3) for k, v in res[c]["all"].items() if isinstance(v, float)}, flush=True)
        return res

    # ---- smaller experiments ----
    async def paired(self, app: str, variants: dict[str, Any]) -> dict[str, Any]:
        """Paired comparison of request variants on the strong model, test split. First variant is the baseline."""
        from llmlens.gateway.pricing import PriceBook

        pb, res, base = PriceBook(), {}, None
        for name, fn in variants.items():
            q, cost, ms = [], [], []
            for ex in wl.load(app, "test"):
                r = await self.p.complete(fn(ex), self.strong)
                q.append(wl.score(app, ex, r.text))
                cost.append(pb.cost(self.strong, r.usage) or 0)
                ms.append(r.latency_ms)
            base = base or (q, cost)
            d = bootstrap_diff(base[0], q)
            res[name] = {"quality": float(np.mean(q)), "dq": d.mean, "dq_lo": d.lo, "dq_hi": d.hi, "cost_saving": 1 - sum(cost) / sum(base[1]),
                         "p50": float(np.percentile(ms, 50)), "n": len(q)}
        return res

    async def ablations(self) -> dict[str, Any]:
        out = {}
        for app in ABLATION_APPS:
            v: dict[str, Any] = {"none": lambda ex, app=app: self.request(app, ex)}
            for k, cfg in ABLATIONS.items():
                v[k] = lambda ex, app=app, cfg=cfg: capped(optimize(self.request(app, ex), cfg)[0])
            out[app] = await self.paired(app, v)
        return out

    async def prompt_versions(self) -> dict[str, Any]:
        return {"docsqa": await self.paired("docsqa", {v: (lambda ex, v=v: self.request("docsqa", ex, v)) for v in ("v1", "v2", "v3-degraded")}),
                "tickettriage": await self.paired("tickettriage", {v: (lambda ex, v=v: self.request("tickettriage", ex, v)) for v in ("v1", "v2")})}


def cache_sweep(pairs: list[dict[str, Any]], emb: Embedder, target: float = 0.01) -> dict[str, Any]:
    """Hit rate vs false-hit rate on labelled question pairs. theta is chosen on val, reported on test."""
    a, b = emb.encode([p["a"] for p in pairs]), emb.encode([p["b"] for p in pairs])
    sim, same = (a * b).sum(1), np.array([p["same"] for p in pairs])
    out: dict[str, Any] = {"n": len(pairs), "target_false_hit_rate": target}

    def table(mask: np.ndarray) -> list[dict[str, float]]:
        rows = []
        for th in np.round(np.arange(0.80, 1.0, 0.01), 2):
            hit = (sim >= th) & mask
            wrong = hit & (same == 0)
            rows.append({"theta": float(th), "hit_rate_on_duplicates": float((hit & (same == 1)).sum() / max(1, ((same == 1) & mask).sum())),
                         "false_hit_rate": float(wrong.sum() / max(1, hit.sum())), "hits": int(hit.sum())})
        return rows

    va, te = (np.array([p["split"] == s for p in pairs]) for s in ("val", "test"))
    out["val"], out["test"] = table(va), table(te)
    ok = [r for r in out["val"] if r["false_hit_rate"] <= target and r["hits"] >= 20]
    out["target_met_on_val"] = bool(ok)
    pick = min(ok, key=lambda r: r["theta"]) if ok else min((r for r in out["val"] if r["hits"] >= 20), key=lambda r: r["false_hit_rate"])
    out["theta"] = pick["theta"]
    out["test_at_theta"] = next(r for r in out["test"] if r["theta"] == pick["theta"])
    return out


def save(name: str, obj: Any, run_dir: Path) -> None:
    for d in (run_dir, RESULTS):
        d.mkdir(parents=True, exist_ok=True)
        (d / f"{name}.json").write_text(json.dumps(obj, indent=1), encoding="utf-8", newline="\n")


async def run(mode: str = "replay", record_limit_s: float = 1e9) -> dict[str, Any]:
    from llmlens.embeddings import get_embedder
    from llmlens.evals.dataset import load_jsonl
    from llmlens.gateway.providers import MultiProvider

    s = get_settings()
    emb = get_embedder()
    p = RecordReplayProvider(MultiProvider() if mode != "replay" else None, CASSETTE, "auto" if mode != "replay" else "replay")
    b = Bench(p, emb, s.model_strong, s.model_cheap, extra=[s.model_judge] if s.model_judge.startswith("local/") else [])
    if mode == "record":
        return await b.record(record_limit_s)
    run_dir = ROOT / "bench" / "runs" / time.strftime("%Y%m%d-%H%M%S")
    pairs_file = ROOT / "data" / "raw" / "quora_pairs.jsonl"
    prev = RESULTS / "cache_sweep.json"
    if pairs_file.exists():
        sweep = cache_sweep(load_jsonl(pairs_file), emb)
    else:  # raw pairs are not in Git: reuse the stored sweep
        sweep = json.loads(prev.read_text(encoding="utf-8"))
    router, rinfo = await b.train_router()
    casc = await b.tune_cascade()
    router.save(ROOT / s.router_model_path)
    table = await b.main_table(router, sweep["theta"], {"min_avg_logprob": casc["chosen"]})
    models = await b.models()
    abl, prm = await b.ablations(), await b.prompt_versions()
    pts = [{"name": c, "cost": t["all"]["cost_per_1k"], "quality": t["all"]["quality"], "lo": t["all"]["lo"], "hi": t["all"]["hi"]} for c, t in table.items()]
    (ROOT / "docs" / "IMAGES").mkdir(parents=True, exist_ok=True)
    plot(pts, str(ROOT / "docs/IMAGES/pareto.png"), "Quality vs cost, all workloads pooled (test split)")
    plot([], str(ROOT / "docs/IMAGES/router_sweep.png"), "Learned router: cost-quality curve across τ (test split, macro average)", rinfo["test_sweep"])
    summary = {"created": time.strftime("%Y-%m-%d %H:%M:%S"), "strong": s.model_strong, "cheap": s.model_cheap, "sizes": b.sizes, "theta": sweep["theta"], "tau": router.tau,
               "cascade_logprob": casc["chosen"], "table": table, "pareto_front": frontier(pts)}
    for n, o in (("summary", summary), ("router", rinfo), ("cascade", casc), ("cache_sweep", sweep), ("ablations", abl), ("prompt_versions", prm), ("models", models)):
        save(n, o, run_dir)
    try:
        import mlflow

        mlflow.set_tracking_uri(s.mlflow_tracking_uri)
        mlflow.set_experiment("llmlens-bench")
        for c, t in table.items():
            with mlflow.start_run(run_name=c):
                mlflow.log_params({"strong": s.model_strong, "cheap": s.model_cheap, "theta": sweep["theta"], "tau": router.tau})
                mlflow.log_metrics({k: v for k, v in t["all"].items() if isinstance(v, (int, float))})
    except Exception as e:
        print("MLflow logging skipped:", e)
    return summary
