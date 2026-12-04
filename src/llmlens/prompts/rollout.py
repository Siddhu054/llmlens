"""A/B split, shadow and canary rollouts."""
from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Any

from llmlens.evals.stats import bootstrap_diff
from llmlens.ingest.models import Rollout
from llmlens.ingest.store import SqlTraceStore


@dataclass
class Assignment:
    version: str
    shadow_version: str | None = None


def assign(r: Rollout | None, unit: str, default: str) -> Assignment:
    """Sticky assignment by hashing the unit (session or user id)."""
    if r is None or r.status != "active":
        return Assignment(default)
    if r.mode == "shadow":
        return Assignment(r.base_version, r.candidate_version)
    h = int(hashlib.sha256(f"{r.id}:{unit}".encode()).hexdigest()[:8], 16) / 0xFFFFFFFF * 100
    return Assignment(r.candidate_version if h < r.percent else r.base_version)


class RolloutManager:
    def __init__(self, store: SqlTraceStore):
        self.store = store

    def start(self, prompt: str, mode: str, base: str, candidate: str, percent: float = 10.0) -> int:
        if mode not in ("ab", "shadow", "canary"):
            raise ValueError(mode)
        with self.store.session.begin() as db:
            for r in db.query(Rollout).filter_by(prompt=prompt, status="active"):
                r.status = "stopped"
            r = Rollout(prompt=prompt, mode=mode, base_version=base, candidate_version=candidate, percent=percent)
            db.add(r)
            db.flush()
            return r.id

    def active(self, prompt: str) -> Rollout | None:
        with self.store.session() as db:
            return db.query(Rollout).filter_by(prompt=prompt, status="active").order_by(Rollout.id.desc()).first()

    def all(self) -> list[Rollout]:
        with self.store.session() as db:
            return db.query(Rollout).order_by(Rollout.id.desc()).all()

    def guard(self, rollout_id: int, base_scores: list[float], cand_scores: list[float], max_drop: float = 0.05,
              min_samples: int = 20) -> dict[str, Any]:
        """Canary guardrail on live scores: roll back when the drop is credibly above ``max_drop``."""
        with self.store.session.begin() as db:
            r = db.get(Rollout, rollout_id)
            assert r is not None
            ev: dict[str, Any] = {"n_base": len(base_scores), "n_candidate": len(cand_scores), "action": "wait"}
            if min(len(base_scores), len(cand_scores)) >= min_samples:
                d = bootstrap_diff(base_scores, cand_scores, paired=False)
                ev |= {"diff": d.mean, "ci": [d.lo, d.hi], "action": "continue"}
                if d.mean < -max_drop and d.hi < 0:
                    ev["action"] = "rollback"
                    if r.mode == "canary":
                        r.status = "rolled_back"
            r.evidence = ev
            return ev


async def run_with_shadow(a: Assignment, call: Any, record: Any) -> Any:
    """Return the served answer; run the shadow in the background and only record it.

    ``call(version) -> result``; ``record(version, result)``. Shadow errors never reach the user.
    """
    import asyncio

    served = await call(a.version)
    if a.shadow_version:
        async def _shadow() -> None:
            try:
                record(a.shadow_version, await call(a.shadow_version))
            except Exception as e:
                record(a.shadow_version, e)

        task = asyncio.create_task(_shadow())
        _TASKS.add(task)
        task.add_done_callback(_TASKS.discard)
    return served


_TASKS: set[Any] = set()
