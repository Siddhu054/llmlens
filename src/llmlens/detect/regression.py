"""CUSUM for slow degradation, and version-aware comparison of live scores."""
from __future__ import annotations

import math

from llmlens.detect.anomalies import Verdict
from llmlens.evals.stats import bootstrap_diff


class Cusum:
    """One-sided CUSUM on standardised values. The reference mean/sd are frozen after warm-up."""

    def __init__(self, direction: str = "down", k: float = 0.5, h: float = 6.0, warmup: int = 10, min_delta: float = 0.0):
        self.direction, self.k, self.h, self.warmup, self.min_delta = direction, k, h, warmup, min_delta
        self.ref: list[float] = []
        self.mu = self.sd = self.s = 0.0
        self.since: list[float] = []

    def update(self, x: float) -> Verdict:
        if len(self.ref) < self.warmup:
            self.ref.append(x)
            if len(self.ref) == self.warmup:
                self.mu = sum(self.ref) / self.warmup
                var = sum((v - self.mu) ** 2 for v in self.ref) / (self.warmup - 1)
                # Small-sample sd is optimistic: inflate it, and never go below 1% of the level.
                self.sd = max(1.25 * math.sqrt(var), 0.01 * abs(self.mu), 1e-6)
            return Verdict(False, x, self.mu)
        z = (x - self.mu) / self.sd
        if self.direction == "down":
            z = -z
        self.s = max(0.0, self.s + min(z, self.h) - self.k)  # cap so a single outlier cannot fire alone
        self.since = [] if self.s == 0 else [*self.since, x]
        shift = abs(sum(self.since) / len(self.since) - self.mu) if self.since else 0.0
        fire = self.s > self.h and len(self.since) >= 2 and shift >= self.min_delta
        v = Verdict(fire, x, self.mu, self.s, f"CUSUM={self.s:.1f} > {self.h}, mean shift {shift:.3f}")
        if fire:
            self.s, self.since = 0.0, []
        return v


def compare_versions(old: list[float], new: list[float], max_drop: float = 0.05, min_samples: int = 20) -> Verdict:
    """Unpaired comparison of live scores for two prompt versions."""
    if min(len(old), len(new)) < min_samples:
        return Verdict(False, 0.0, 0.0, detail="insufficient samples")
    d = bootstrap_diff(old, new, paired=False)
    return Verdict(d.mean < -max_drop and d.hi < 0, sum(new) / len(new), sum(old) / len(old),
                   detail=f"diff {d.mean:+.3f} CI [{d.lo:+.3f}, {d.hi:+.3f}]")
