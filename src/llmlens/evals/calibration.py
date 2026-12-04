"""Judge calibration: agreement with labels and bias checks."""
from __future__ import annotations

from typing import Any

import numpy as np
from scipy import stats as st

from llmlens.evals.stats import cohen_kappa

KAPPA_MIN = 0.6


def agreement(labels: list[int], preds: list[int | None]) -> dict[str, Any]:
    pairs = [(a, b) for a, b in zip(labels, preds, strict=True) if b is not None]
    if not pairs:
        return {"n": 0, "unparseable": len(labels), "trusted": False}
    a, b = [p[0] for p in pairs], [int(p[1]) for p in pairs]
    cm = {f"label{x}_judge{y}": sum(1 for i, j in pairs if i == x and j == y) for x in (0, 1) for y in (0, 1)}
    k = cohen_kappa(a, b)
    varied = len(set(a)) > 1 and len(set(b)) > 1
    return {"n": len(pairs), "unparseable": len(labels) - len(pairs),
            "accuracy": float(np.mean(np.array(a) == np.array(b))), "kappa": k,
            "spearman": float(st.spearmanr(a, b).statistic) if varied else 0.0,
            "confusion": cm, "trusted": bool(k >= KAPPA_MIN), "kappa_min": KAPPA_MIN}


def verbosity_bias(orig: list[float | None], padded: list[float | None]) -> dict[str, float]:
    """Same fact, longer wording: a fair judge does not change its score."""
    p = [(a, b) for a, b in zip(orig, padded, strict=True) if a is not None and b is not None]
    if not p:
        return {"n": 0}
    return {"n": len(p), "mean_change": float(np.mean([b - a for a, b in p])),
            "flip_up_rate": float(np.mean([b > a for a, b in p])),
            "flip_down_rate": float(np.mean([b < a for a, b in p]))}


def self_preference(same_family: list[float], other_family: list[float]) -> dict[str, float]:
    """Judge-minus-deterministic gap for outputs of the judge's own family vs another family."""
    d = {"n_same": float(len(same_family)), "n_other": float(len(other_family))}
    if same_family and other_family:
        d["gap"] = float(np.mean(same_family) - np.mean(other_family))
    return d
