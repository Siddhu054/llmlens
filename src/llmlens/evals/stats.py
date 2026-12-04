"""Bootstrap confidence intervals and paired tests."""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from scipy import stats as st


@dataclass
class Interval:
    mean: float
    lo: float
    hi: float
    n: int


def bootstrap_mean(x: Sequence[float], confidence: float = 0.95, n_boot: int = 4000, seed: int = 0) -> Interval:
    a = np.asarray(x, float)
    if len(a) == 0:
        return Interval(float("nan"), float("nan"), float("nan"), 0)
    idx = np.random.default_rng(seed).integers(0, len(a), (n_boot, len(a)))
    lo, hi = np.quantile(a[idx].mean(1), [(1 - confidence) / 2, (1 + confidence) / 2])
    return Interval(float(a.mean()), float(lo), float(hi), len(a))


def bootstrap_diff(base: Sequence[float], cand: Sequence[float], confidence: float = 0.95, n_boot: int = 4000,
                   seed: int = 0, paired: bool = True) -> Interval:
    """Interval for mean(cand) - mean(base). Paired resamples examples, unpaired resamples each arm."""
    b, c = np.asarray(base, float), np.asarray(cand, float)
    if paired:
        if len(b) != len(c):
            raise ValueError("paired samples must have equal length")
        return bootstrap_mean(c - b, confidence, n_boot, seed)
    rng = np.random.default_rng(seed)
    d = (c[rng.integers(0, len(c), (n_boot, len(c)))].mean(1) - b[rng.integers(0, len(b), (n_boot, len(b)))].mean(1))
    lo, hi = np.quantile(d, [(1 - confidence) / 2, (1 + confidence) / 2])
    return Interval(float(c.mean() - b.mean()), float(lo), float(hi), min(len(b), len(c)))


def mcnemar(base: Sequence[int], cand: Sequence[int]) -> float:
    """Exact two-sided McNemar p-value for paired binary outcomes."""
    b = sum(1 for x, y in zip(base, cand, strict=True) if x and not y)
    c = sum(1 for x, y in zip(base, cand, strict=True) if y and not x)
    return 1.0 if b + c == 0 else float(st.binomtest(b, b + c, 0.5).pvalue)


def paired_effect_size(base: Sequence[float], cand: Sequence[float]) -> float:
    """Cohen's d for paired differences (0 when there is no variation)."""
    d = np.asarray(cand, float) - np.asarray(base, float)
    sd = d.std(ddof=1) if len(d) > 1 else 0.0
    return float(d.mean() / sd) if sd > 0 else 0.0


def cohen_kappa(a: Sequence[int], b: Sequence[int]) -> float:
    x, y = np.asarray(a), np.asarray(b)
    po = float((x == y).mean())
    pe = float(sum((x == k).mean() * (y == k).mean() for k in set(x) | set(y)))
    return 1.0 if pe == 1 else (po - pe) / (1 - pe)
