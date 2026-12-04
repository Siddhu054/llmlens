"""Learned router: P(cheap model is sufficient) >= tau -> cheap."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from llmlens.gateway.router.features import build
from llmlens.interfaces import Embedder, LLMRequest, RouteDecision


def make_model(kind: str = "logreg") -> Any:
    from sklearn.ensemble import GradientBoostingClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    if kind == "gb":
        return GradientBoostingClassifier(n_estimators=60, max_depth=2, random_state=0)
    return make_pipeline(StandardScaler(), LogisticRegression(C=0.02, max_iter=2000, random_state=0))


class LearnedRouter:
    def __init__(self, model: Any, embedder: Embedder | None, strong: str, cheap: str, tau: float):
        self.model, self.emb, self.strong, self.cheap, self.tau = model, embedder, strong, cheap, tau

    @classmethod
    def train(cls, reqs: list[LLMRequest], labels: list[int], embedder: Embedder | None, strong: str, cheap: str,
              tau: float = 0.8, kind: str = "logreg") -> LearnedRouter:
        m = make_model(kind)
        m.fit(build(reqs, embedder), np.asarray(labels))
        return cls(m, embedder, strong, cheap, tau)

    def proba(self, reqs: list[LLMRequest]) -> np.ndarray:
        return self.model.predict_proba(build(reqs, self.emb))[:, 1]

    def route(self, req: LLMRequest, allowed: list[str]) -> RouteDecision:
        p = float(self.proba([req])[0])
        cheap = p >= self.tau
        return RouteDecision(model=self.cheap if cheap else self.strong, p_cheap_ok=p,
                             reason=f"learned:p={p:.2f}{'>=' if cheap else '<'}tau={self.tau:.2f}")

    def save(self, path: str | Path) -> None:
        import joblib

        Path(path).parent.mkdir(parents=True, exist_ok=True)
        joblib.dump({"model": self.model, "uses_emb": self.emb is not None}, path)

    @classmethod
    def load(cls, path: str | Path, embedder: Embedder, strong: str, cheap: str, tau: float) -> LearnedRouter:
        import joblib

        d = joblib.load(path)  # only load files this project wrote (joblib executes pickles)
        return cls(d["model"], embedder if d["uses_emb"] else None, strong, cheap, tau)
