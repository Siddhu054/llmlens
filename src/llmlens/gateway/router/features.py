"""Router features: cheap hand-made signals plus the query embedding."""
from __future__ import annotations

import re

import numpy as np

from llmlens.gateway.tokens import count_messages
from llmlens.interfaces import Embedder, LLMRequest

APPS = ["docsqa", "tickettriage", "summarizer"]
FEATURE_NAMES = ["log_tokens", "q_words", "has_code", "has_number", "has_table", "n_chunks", "wants_json",
                 "non_ascii", "wh_why_how", *[f"app_{a}" for a in APPS]]


def handcrafted(req: LLMRequest) -> np.ndarray:
    last = req.last_user()
    q = last.rsplit("\n\n", 1)[-1]
    return np.asarray([
        np.log1p(count_messages(req.messages)),
        min(len(q.split()), 200) / 20,
        float("```" in last or bool(re.search(r"\w+\(\w*\)|def |class ", last))),
        float(bool(re.search(r"\d", q))),
        float(last.count("|") > 6),
        float(len(re.findall(r"(?m)^\[\d+\] ", last))),
        float(req.response_format is not None or "json" in q.lower()),
        sum(ord(c) > 127 for c in q) / (len(q) or 1),
        float(bool(re.match(r"(?i)\s*(why|how)\b", q))),
        *[float(req.meta.app_id == a) for a in APPS],
    ], dtype=np.float32)


def build(reqs: list[LLMRequest], emb: Embedder | None) -> np.ndarray:
    hand = np.stack([handcrafted(r) for r in reqs])
    if emb is None:
        return hand
    return np.hstack([hand, emb.encode([r.last_user().rsplit("\n\n", 1)[-1][:1000] for r in reqs])])
