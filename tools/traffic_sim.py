"""Traffic simulator: 10 apps, realistic profiles, scheduled fault injection, virtual time.

Spans go straight to a trace store with synthetic timestamps, so hours of traffic take seconds.
Faults are *simulated* signals: the report measures the detectors, not real provider outages.
"""
from __future__ import annotations

import asyncio
import json
import random
import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from llmlens.gateway.pricing import PriceBook
from llmlens.interfaces import Usage


@dataclass
class Profile:
    app: str
    rpm: float
    prompt_tokens: float
    out_tokens: float
    latency_ms: float
    repeat: float
    error: float
    cheap_share: float
    topics: list[str]
    kind: str = "chat"


def _t(s: str) -> list[str]:
    return s.split("|")


PROFILES = [
    Profile("docsqa", 40, 600, 12, 900, 0.3, 0.005, 0.4, _t("how do I install the package|what does the config option do|which python versions are supported|how can I read a file|where are logs written"), "rag"),
    Profile("tickettriage", 40, 250, 40, 700, 0.05, 0.005, 0.7, _t("the parcel is late|I was charged twice|the device will not start|I cannot sign in|I want a refund"), "json"),
    Profile("summarizer", 30, 900, 60, 1500, 0.05, 0.005, 0.5, _t("summarize the meeting about budget|summarize the interview|summarize the planning call|summarize the incident review")),
    Profile("sim-chat", 80, 300, 120, 1200, 0.1, 0.01, 0.6, _t("tell me a joke|plan a weekend trip|recommend a book|explain black holes")),
    Profile("sim-search", 120, 120, 20, 350, 0.5, 0.003, 0.9, _t("best laptop stand|running shoes wide fit|quiet vacuum cleaner|usb c hub")),
    Profile("sim-codegen", 30, 1200, 300, 3500, 0.05, 0.02, 0.2, _t("write a sort function|fix this null pointer|add unit tests|refactor the parser")),
    Profile("sim-email", 35, 400, 150, 1400, 0.1, 0.008, 0.5, _t("draft a follow up|decline the invitation politely|announce the release|ask for a meeting")),
    Profile("sim-moderation", 150, 90, 5, 250, 0.2, 0.002, 1.0, _t("is this comment rude|is this spam|does this contain threats|is this advertising")),
    Profile("sim-translate", 60, 200, 200, 1000, 0.15, 0.005, 0.7, _t("translate the menu|translate this contract clause|translate the greeting card|translate the manual")),
    Profile("sim-agent", 30, 2500, 180, 5000, 0.0, 0.03, 0.1, _t("book a table and add to calendar|compare three suppliers|collect weekly metrics|triage the inbox")),
]
FILLER = "for my team please quickly because the project needs it and we are not sure about the details of version two".split()
DRIFT_TOPICS = _t("crypto wallet recovery phrase lost|bitcoin mining rig overheating|exchange rate of ethereum tokens|blockchain gas fees too high")


@dataclass
class Fault:
    """``kind``: outage | latency | rate_limit | prompt_regression | retrieval_break | cost_spike | drift"""

    kind: str
    app: str
    start: float  # virtual seconds from the beginning of the run
    end: float
    level: float = 1.0


EXPECTED = {  # alert types that point at the right cause
    "outage": {"error_spike"}, "rate_limit": {"error_spike"}, "latency": {"latency_spike"},
    "prompt_regression": {"quality_drop", "schema_failures"}, "retrieval_break": {"retrieval_drop", "quality_drop"},
    "cost_spike": {"cost_spike", "token_spike"}, "drift": {"query_drift"}}


@dataclass
class Sim:
    seed: int = 0
    t0: float = 1_700_000_000.0
    faults: list[Fault] = field(default_factory=list)
    apps: list[str] | None = None
    rpm_scale: float = 1.0

    def __post_init__(self) -> None:
        self.t0 = self.t0 // 60 * 60
        self.rng, self.np = random.Random(self.seed), np.random.default_rng(self.seed)
        self.prices = PriceBook()
        self.seen: dict[str, list[str]] = {}

    def active(self, app: str, t: float, kind: str) -> Fault | None:
        return next((f for f in self.faults if f.kind == kind and f.app in (app, "*") and f.start <= t < f.end), None)

    def _id(self, n: int) -> str:
        return f"{self.rng.getrandbits(n * 4):0{n}x}"

    def minute(self, m: int) -> list[dict[str, Any]]:
        spans: list[dict[str, Any]] = []
        for p in PROFILES:
            if self.apps and p.app not in self.apps:
                continue
            for _ in range(int(self.np.poisson(p.rpm * self.rpm_scale))):
                spans += self.request(p, m * 60 + self.rng.random() * 60)
        return spans

    def request(self, p: Profile, t: float) -> list[dict[str, Any]]:
        r, ts = self.rng, self.t0 + t
        topics = DRIFT_TOPICS if self.active(p.app, t, "drift") else p.topics
        prior = self.seen.setdefault(p.app, [])
        hit = bool(prior) and r.random() < p.repeat
        q = r.choice(prior) if hit else f"{r.choice(topics)} {' '.join(r.sample(FILLER, 4))}"
        if not hit:
            prior.append(q)
            del prior[:-200]
        model = "mock/cheap" if r.random() < p.cheap_share else "mock/strong"
        version = "v2" if self.active(p.app, t, "prompt_regression") else "v1"
        in_tok = int(p.prompt_tokens * float(self.np.lognormal(0, 0.25)))
        if f := self.active(p.app, t, "cost_spike"):
            in_tok = int(in_tok * (1 + 3 * f.level))
        out_tok = max(1, int(p.out_tokens * float(self.np.lognormal(0, 0.3))))
        lat = p.latency_ms * float(self.np.lognormal(0, 0.25))
        if f := self.active(p.app, t, "latency"):
            lat *= 1 + 3 * f.level
        err = "server_error" if r.random() < p.error else None
        if (f := self.active(p.app, t, "outage")) and r.random() < 0.6 * f.level:
            err = r.choice(["server_error", "timeout"])
        if (f := self.active(p.app, t, "rate_limit")) and r.random() < 0.5 * f.level:
            err = "rate_limit"
        if hit:
            err, lat, in_tok, out_tok = None, 8.0, 0, 0
        cost = self.prices.cost(model, Usage(input_tokens=in_tok, output_tokens=out_tok)) or 0.0
        trace, root, llm = self._id(32), self._id(16), self._id(16)
        prompt, resp = self._texts(p, q, t)
        end = ts + lat / 1000
        attrs: dict[str, Any] = {
            "llmlens.app": p.app, "llmlens.kind": "llm", "llmlens.prompt": prompt, "llmlens.prompt_id": p.app, "llmlens.prompt_version": version,
            "gen_ai.request.model": "auto", "gen_ai.response.model": model, "gen_ai.provider.name": "mock", "gen_ai.usage.input_tokens": in_tok,
            "gen_ai.usage.output_tokens": out_tok, "llmlens.latency_ms": lat, "llmlens.ttft_ms": lat / 3, "llmlens.cache": "exact" if hit else "miss",
            "llmlens.route_reason": "sim", "llmlens.cost_usd": 0.0 if err else cost, "llmlens.simulated": True}
        if err:
            attrs["error.type"] = err
        else:
            attrs["llmlens.response"] = resp
        st = "error" if err else "ok"
        out: list[dict[str, Any]] = [{"trace_id": trace, "span_id": root, "parent_id": None, "name": "app.request", "kind": "app", "start": ts - 0.01, "end": end + 0.01, "status": st, "app_id": p.app, "attrs": {"llmlens.app": p.app}},
               {"trace_id": trace, "span_id": llm, "parent_id": root, "name": "llm.generate", "kind": "llm", "start": ts, "end": end, "status": st, "app_id": p.app, "attrs": attrs}]
        if p.kind == "rag":
            base = 0.35 if self.active(p.app, t, "retrieval_break") else 0.72
            out.append({"trace_id": trace, "span_id": self._id(16), "parent_id": root, "name": "retrieval", "kind": "retrieval", "start": ts - 0.009, "end": ts - 0.001, "status": "ok", "app_id": p.app,
                        "attrs": {"llmlens.app": p.app, "llmlens.chunk_scores": [float(np.clip(self.np.normal(base - 0.04 * i, 0.06), 0, 1)) for i in range(4)]}})
        return out

    def _texts(self, p: Profile, q: str, t: float) -> tuple[str, str]:
        bad = self.active(p.app, t, "prompt_regression")
        rb = self.active(p.app, t, "retrieval_break")
        if p.kind == "rag":
            ctx = "the setting is documented in the guide under section " + q
            resp = "I don't know." if (rb and self.rng.random() < 0.7) or self.rng.random() < 0.06 else "documented in the guide under section"
            if bad and self.rng.random() < 0.7:
                resp = "Long ago wonderful stories began somewhere else entirely, dear reader"
            return f"system: answer\nuser: Passages:\n[1] {ctx}\n\nQuestion: {q}", resp
        if p.kind == "json":
            good = json.dumps({"category": "billing", "priority": "low", "order_id": None, "product": None})
            broken = self.rng.random() < (0.5 if bad else 0.02)
            return f"system: triage\nuser: {q}", "Sure! Here is the category you asked for." if broken else good
        return f"system: {p.app}\nuser: {q}", "" if bad and self.rng.random() < 0.5 else "A short simulated reply about " + q


async def run(sim: Sim, minutes: int, store: Any, monitor: Any, worker: Any) -> list[dict[str, Any]]:
    """Feed the platform minute by minute: ingest -> online eval -> detectors. Returns fired alerts."""
    fired: list[dict[str, Any]] = []
    for m in range(minutes):
        store.write_spans(sim.minute(m))
        end = sim.t0 + (m + 1) * 60
        await worker.run_once(now=end + worker.settle_s, limit=5000)
        for a in monitor.tick(end):
            fired.append({**a, "minute": (end - sim.t0) / 60})
    return fired


def stack(seed: int, url: str = "sqlite://", rate: float = 0.3) -> tuple[Any, Any, Any]:
    from llmlens.detect.alerts import AlertManager, DbNotifier
    from llmlens.detect.monitor import Monitor
    from llmlens.embeddings import HashEmbedder
    from llmlens.ingest.store import SqlTraceStore, make_engine
    from llmlens.online.sampler import Sampler, SamplerConfig
    from llmlens.online.workers import OnlineWorker

    st = SqlTraceStore(make_engine(url), "redacted", create=True)
    mon = Monitor(st, AlertManager(st, [DbNotifier(st)]), embedder=HashEmbedder())
    return st, mon, OnlineWorker(st, Sampler(SamplerConfig(rate=rate), seed), None, settle_s=0.0)


CASES = [("outage", "sim-chat"), ("rate_limit", "sim-search"), ("latency", "summarizer"), ("prompt_regression", "tickettriage"),
         ("prompt_regression", "docsqa"), ("retrieval_break", "docsqa"), ("cost_spike", "sim-email"), ("drift", "sim-translate")]
WARM, DUR, TAIL = 30, 30, 10


async def fault_report(seeds: int = 5, stationary_minutes: int = 120, level: float = 1.0) -> dict[str, Any]:
    """Each case: 30 min normal, 30 min fault. Plus stationary runs to count false alarms."""
    rows: list[dict[str, Any]] = []
    for kind, app in CASES:
        ttd, correct, false_before, collateral = [], 0, 0, 0
        for s in range(seeds):
            sim = Sim(seed=1000 + s, faults=[Fault(kind, app, WARM * 60, (WARM + DUR) * 60, level)], apps=[app, "sim-moderation", "sim-agent"])
            fired = await run(sim, WARM + DUR, *stack(s))
            false_before += sum(a["minute"] <= WARM for a in fired)
            hits = [a for a in fired if a["app"] == app and a["minute"] > WARM and a["rule"] in EXPECTED[kind]]
            collateral += sum(a["app"] != app and a["minute"] > WARM for a in fired)
            if hits:
                ttd.append(hits[0]["minute"] - WARM)
            first = next((a for a in fired if a["app"] == app and a["minute"] > WARM), None)
            correct += bool(first and first["rule"] in EXPECTED[kind])
        rows.append({"fault": kind, "app": app, "runs": seeds, "detected": len(ttd), "median_ttd_min": float(np.median(ttd)) if ttd else None,
                     "max_ttd_min": max(ttd) if ttd else None, "first_alert_correct": correct, "false_alarms_before": false_before, "alerts_on_other_apps": collateral})
        print(rows[-1], flush=True)
    quiet: list[dict[str, Any]] = []
    for s in range(seeds):
        fired = await run(Sim(seed=5000 + s, rpm_scale=0.6), stationary_minutes, *stack(s))
        quiet.append({"seed": s, "alerts": len(fired), "rules": [f"{a['rule']}:{a['app']}@{a['minute']:.0f}" for a in fired]})
        print("stationary", quiet[-1], flush=True)
    hours = seeds * stationary_minutes / 60 * len(PROFILES)
    total = sum(q["alerts"] for q in quiet)
    return {"cases": rows, "stationary": quiet, "stationary_app_hours": hours, "false_alarms_per_app_day": total / hours * 24, "level": level,
            "note": "virtual-time simulation with synthetic signals; detection granularity is one minute"}


async def seed_demo(url: str, hours: float = 6) -> dict[str, int]:
    """Fill a database with recent traffic including a few faults, for the dashboard."""
    mins = int(hours * 60)
    f = [Fault("latency", "summarizer", mins * 30, mins * 35), Fault("outage", "sim-chat", mins * 45, mins * 48),
         Fault("prompt_regression", "tickettriage", mins * 50, mins * 60), Fault("cost_spike", "sim-email", mins * 40, mins * 60)]
    sim = Sim(seed=7, t0=time.time() - mins * 60, faults=f, rpm_scale=0.25)
    st, mon, w = stack(7, url)
    for r in mon.rules:
        r["min_samples"] = max(3, r.get("min_samples", 1) // 4)
    await run(sim, mins, st, mon, w)
    from llmlens.ingest.rollups import build_rollups

    build_rollups(st, sim.t0, sim.t0 + mins * 60, 60)
    build_rollups(st, sim.t0, sim.t0 + mins * 60, 3600)
    return st.counts()


async def live(url: str, seconds: float, rps: float, faults: list[str]) -> dict[str, int]:
    """Send real HTTP requests for the simulated apps to a running gateway."""
    import httpx

    from llmlens.config import load_yaml

    keys, sent = load_yaml("apps.yaml")["apps"], {"ok": 0, "error": 0}
    sim, t0 = Sim(seed=int(time.time())), time.time()
    async with httpx.AsyncClient(timeout=30) as c:
        while time.time() - t0 < seconds:
            p = sim.rng.choice(PROFILES)
            q = f"{sim.rng.choice(DRIFT_TOPICS if 'drift' in faults else p.topics)} {' '.join(sim.rng.sample(FILLER, 2))}"
            if "cost_spike" in faults:
                q += " context" * 800
            try:
                r = await c.post(url.rstrip("/") + "/chat/completions", headers={"authorization": "Bearer " + keys[p.app]["key"]},
                                 json={"model": "auto", "temperature": 0, "messages": [{"role": "user", "content": q}]})
                sent["ok" if r.status_code == 200 else "error"] += 1
            except httpx.HTTPError:
                sent["error"] += 1
            await asyncio.sleep(1 / rps)
    return sent
