"""Spike detection: EWMA baseline with a robust z-score."""
from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass
class Verdict:
    alert: bool
    value: float
    baseline: float
    z: float = 0.0
    detail: str = ""


class EwmaSpike:
    """Online detector. Flagged points do not update the baseline, so an incident cannot hide itself."""

    def __init__(self, direction: str = "up", z: float = 5.0, alpha: float = 0.15, warmup: int = 10,
                 min_ratio: float = 0.0, min_delta: float = 0.0, confirm: int = 1):
        self.direction, self.z, self.alpha, self.warmup = direction, z, alpha, warmup
        self.min_ratio, self.min_delta, self.confirm = min_ratio, min_delta, confirm
        self.mean, self.var, self.n, self.streak = 0.0, 0.0, 0, 0

    def update(self, x: float) -> Verdict:
        if self.n >= self.warmup:
            sd = max(math.sqrt(self.var), 0.05 * abs(self.mean), 1e-6)
            d = (x - self.mean) if self.direction == "up" else (self.mean - x)
            zed = d / sd
            lo, hi = (self.mean, x) if self.direction == "up" else (x, self.mean)
            ratio_ok = self.min_ratio == 0 or hi >= self.min_ratio * max(lo, 1e-12)
            if zed >= self.z and ratio_ok and d >= self.min_delta:
                self.streak += 1
                return Verdict(self.streak >= self.confirm, x, self.mean, zed, f"z={zed:.1f} vs EWMA {self.mean:.4g}")
        self.streak = 0
        if self.n == 0:
            self.mean = x
        else:
            a = max(self.alpha, 1 / (self.n + 1))  # plain average during early warm-up
            diff = x - self.mean
            self.mean += a * diff
            self.var = (1 - a) * (self.var + a * diff * diff)
        self.n += 1
        return Verdict(False, x, self.mean)
