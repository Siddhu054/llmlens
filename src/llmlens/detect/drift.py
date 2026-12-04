"""Embedding drift of queries against a reference window."""
from __future__ import annotations

import numpy as np

from llmlens.interfaces import Embedder


def mmd2(x: np.ndarray, y: np.ndarray) -> float:
    """Unbiased MMD^2 with a linear+RBF kernel on unit vectors."""
    def k(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        return np.exp(-np.clip(2 - 2 * a @ b.T, 0, None) / 0.8)

    n, m = len(x), len(y)
    kxx, kyy = k(x, x), k(y, y)
    return float((kxx.sum() - np.trace(kxx)) / (n * (n - 1)) + (kyy.sum() - np.trace(kyy)) / (m * (m - 1)) - 2 * k(x, y).mean())


def drift_test(ref: np.ndarray, cur: np.ndarray, n_perm: int = 200, seed: int = 0) -> dict[str, float]:
    """Permutation two-sample test. ``score`` = observed MMD / 99.5th percentile under the null (>1: drift)."""
    obs = mmd2(ref, cur)
    pool = np.vstack([ref, cur])
    rng = np.random.default_rng(seed)
    null = []
    for _ in range(n_perm):
        p = rng.permutation(len(pool))
        null.append(mmd2(pool[p[: len(ref)]], pool[p[len(ref):]]))
    crit = max(float(np.quantile(null, 0.995)), 1e-6)
    cd = float(1 - np.dot(_unit(ref.mean(0)), _unit(cur.mean(0))))
    return {"mmd2": obs, "score": obs / crit, "p": float((np.sum(np.array(null) >= obs) + 1) / (n_perm + 1)), "centroid_distance": cd}


def _unit(v: np.ndarray) -> np.ndarray:
    return v / (np.linalg.norm(v) or 1)


class DriftDetector:
    """The first ``ref_size`` queries form the reference; later windows of ``window`` are tested."""

    def __init__(self, emb: Embedder, ref_size: int = 200, window: int = 60):
        self.emb, self.ref_size, self.window = emb, ref_size, window
        self.ref: list[str] = []
        self.buf: list[str] = []
        self._ref_vecs: np.ndarray | None = None

    def add(self, queries: list[str]) -> dict[str, float] | None:
        for q in queries:
            (self.ref if len(self.ref) < self.ref_size else self.buf).append(q)
        if len(self.buf) < self.window:
            return None
        cur, self.buf = self.buf[-self.window:], []
        if self._ref_vecs is None:
            self._ref_vecs = self.emb.encode(self.ref)
        # Cap the reference so the test cost stays bounded.
        return drift_test(self._ref_vecs[:200], self.emb.encode(cur))
