"""Which production traces get an online evaluation."""
from __future__ import annotations

import random

from pydantic import BaseModel


class SamplerConfig(BaseModel):
    rate: float = 0.05
    errors: float = 1.0
    negative_feedback: float = 1.0
    long_query_words: int = 80
    long_query_rate: float = 0.25
    semantic_hits: float = 0.2


class Sampler:
    def __init__(self, cfg: SamplerConfig | None = None, seed: int = 0):
        self.cfg, self.rng = cfg or SamplerConfig(), random.Random(seed)

    def keep(self, *, error: bool = False, feedback: int | None = None, query: str = "", cache: str = "miss") -> str | None:
        """The reason a trace is sampled, or None."""
        c = self.cfg
        # Random first: "random" traces are an unbiased sample and alone feed quality trends.
        rates = [("random", c.rate)]
        if error:
            rates.append(("error", c.errors))
        if feedback is not None and feedback < 0:
            rates.append(("negative_feedback", c.negative_feedback))
        if len(query.split()) > c.long_query_words:
            rates.append(("long_query", c.long_query_rate))
        if cache == "semantic":
            rates.append(("semantic_hit", c.semantic_hits))
        return next((name for name, r in rates if self.rng.random() < r), None)
