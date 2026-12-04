"""Pareto frontier and charts."""
from __future__ import annotations

from typing import Any


def frontier(points: list[dict[str, Any]], x: str = "cost", y: str = "quality") -> list[str]:
    """Names of points that no other point beats on both lower ``x`` and higher ``y``."""
    out = []
    for p in points:
        if not any(q[x] <= p[x] and q[y] >= p[y] and (q[x] < p[x] or q[y] > p[y]) for q in points):
            out.append(p["name"])
    return out


def plot(points: list[dict[str, Any]], path: str, title: str, curve: list[dict[str, Any]] | None = None) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7, 4.5), dpi=140)
    if curve:
        ax.plot([c["cost"] for c in curve], [c["quality"] for c in curve], color="#2a78d6", lw=2, alpha=0.5,
                label="learned router, sweep of τ")
    front = set(frontier(points))
    for p in points:
        on = p["name"] in front
        yerr = [[p["quality"] - p["lo"]], [p["hi"] - p["quality"]]] if "lo" in p else None
        ax.errorbar(p["cost"], p["quality"], yerr=yerr, fmt="o", ms=8, color="#2a78d6" if on else "#898781", capsize=3, lw=1)
        same = [q["name"] for q in points if (q["cost"], q["quality"]) == (p["cost"], p["quality"])]
        if same[0] != p["name"]:
            continue  # coincident points share one label
        ax.annotate(" = ".join(same), (p["cost"], p["quality"]), textcoords="offset points", xytext=(8, 5), fontsize=8)
    ax.set_xlabel("Cost per 1000 requests (USD at configured shadow prices)")
    ax.set_ylabel("Quality (95% CI)")
    ax.set_title(title, loc="left", fontsize=11)
    ax.grid(alpha=0.2)
    ax.spines[["top", "right"]].set_visible(False)
    if curve:
        ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
