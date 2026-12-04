"""Asynchronous online evaluation: poll new traces, sample, score, store. Never on the request path."""
from __future__ import annotations

import asyncio
import logging
import time
from collections import deque
from collections.abc import Callable

from sqlalchemy import select

from llmlens.evals.evaluators.judge import Judge
from llmlens.ingest.models import LLMCall, OnlineScore, Span, Trace
from llmlens.ingest.store import SqlTraceStore
from llmlens.interfaces import EvalScore
from llmlens.online.sampler import Sampler
from llmlens.online.scoring import deterministic_scores, extract, judge_score, quality

log = logging.getLogger("llmlens.online")


class HourlyCap:
    def __init__(self, limit: int, clock: Callable[[], float] = time.time):
        self.limit, self.clock, self.calls = limit, clock, deque[float]()

    def take(self) -> bool:
        now = self.clock()
        while self.calls and self.calls[0] <= now - 3600:
            self.calls.popleft()
        if len(self.calls) >= self.limit:
            return False
        self.calls.append(now)
        return True


class OnlineWorker:
    def __init__(self, store: SqlTraceStore, sampler: Sampler, judge: Judge | None = None, cap: HourlyCap | None = None,
                 settle_s: float = 5.0):
        self.store, self.sampler, self.judge = store, sampler, judge
        self.cap, self.settle_s = cap or HourlyCap(200), settle_s
        self.skipped_by_cap = 0

    async def run_once(self, now: float | None = None, limit: int = 500) -> int:
        """Evaluate traces that have settled (all spans likely arrived). Returns traces scored."""
        cutoff = (time.time() if now is None else now) - self.settle_s
        with self.store.session() as db:
            rows = db.execute(
                select(Trace, LLMCall, Span).join(LLMCall, LLMCall.trace_id == Trace.trace_id)
                .join(Span, Span.span_id == LLMCall.span_id)
                .where(Trace.sampled == 0, Trace.started_at < cutoff).order_by(Trace.started_at).limit(limit)).all()
        n = 0
        results: list[OnlineScore] = []
        for tr, call, sp in rows:
            prompt, query, resp = extract(sp.attrs)
            why = self.sampler.keep(error=bool(call.error_type), feedback=tr.user_feedback, query=query,
                                    cache=call.cache_status)
            if why is None:
                continue
            n += 1
            scores = deterministic_scores(call.app_id, prompt, resp, bool(call.error_type))
            if self.judge and not call.error_type and not resp.startswith("sha256:"):
                if self.cap.take():
                    scores.append(await judge_score(self.judge, query, resp))
                else:
                    self.skipped_by_cap += 1
            if tr.user_feedback is not None:
                scores.append(EvalScore(name="user_feedback", score=float(tr.user_feedback > 0), judged_by="user"))
            q = quality(scores)
            if q is not None and not call.error_type:  # errors have their own metric
                scores.append(EvalScore(name="quality", score=q, judged_by="aggregate", rationale=why))
            results += [OnlineScore(trace_id=tr.trace_id, app_id=call.app_id, model=call.model,
                                    prompt_version=call.prompt_version, evaluator=s.name, score=s.score,
                                    rationale=s.rationale, judged_by=s.judged_by, ts=call.ts)
                        for s in scores if s.score is not None]
        ids = [tr.trace_id for tr, _, _ in rows]
        with self.store.session.begin() as db:
            db.add_all(results)
            for i in range(0, len(ids), 500):
                db.query(Trace).filter(Trace.trace_id.in_(ids[i:i + 500])).update({"sampled": 1})
        return n


async def main_loop(interval_s: float = 10.0) -> None:
    """Worker process: online eval + rollups + detectors + retention."""
    from llmlens.config import get_settings
    from llmlens.detect.alerts import AlertManager, DbNotifier, LogNotifier
    from llmlens.detect.monitor import Monitor
    from llmlens.gateway.providers import MultiProvider
    from llmlens.ingest.rollups import build_rollups
    from llmlens.online.sampler import SamplerConfig
    from llmlens.online.scoring import ONLINE_RUBRIC

    s = get_settings()
    store = SqlTraceStore()
    judge = None if s.model_judge.startswith("mock/") else Judge(MultiProvider(), s.model_judge, ONLINE_RUBRIC)
    w = OnlineWorker(store, Sampler(SamplerConfig(rate=s.online_eval_sample_rate)), judge,
                     HourlyCap(s.online_eval_max_judge_calls_per_hour))
    mon = Monitor(store, AlertManager(store, [DbNotifier(store), LogNotifier()]))
    last = time.time() // 60 * 60
    while True:
        try:
            await w.run_once()
            now = time.time()
            build_rollups(store, now - 180, now, 60)
            if now - last >= 60:
                build_rollups(store, now - 7200, now, 3600)
                # Detect on the last complete minute, after a grace period for late spans.
                end = (now - 15) // 60 * 60
                while last < end:
                    last += 60
                    mon.tick(last)
        except Exception:
            log.exception("worker iteration failed")
        await asyncio.sleep(interval_s)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    asyncio.run(main_loop())
