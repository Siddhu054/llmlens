"""Benchmark workloads W1-W3 built from the labelled datasets. Deterministic."""
from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Any

from llmlens.apps.docsqa import core as qa
from llmlens.apps.summarizer import core as sm
from llmlens.apps.tickettriage import core as tt
from llmlens.config import ROOT
from llmlens.evals.dataset import load_jsonl
from llmlens.evals.evaluators.deterministic import field_f1, parse_json, rouge_l, token_f1
from llmlens.interfaces import LLMRequest

PRIMARY = {"docsqa": "token_f1", "tickettriage": "field_f1", "summarizer": "rouge_l"}
W = {"W1": "docsqa", "W2": "tickettriage", "W3": "summarizer"}


def score(app: str, ex: dict[str, Any], text: str) -> float:
    """Primary deterministic quality metric in [0, 1]."""
    if app == "docsqa":
        return max(token_f1(text, g) for g in ex["gold"])
    if app == "tickettriage":
        return field_f1(parse_json(text), ex["gold"])
    return max(rouge_l(text, g) for g in ex["gold"])


def load(app: str, split: str | None = None) -> list[dict[str, Any]]:
    rows = load_jsonl(ROOT / "evals" / app / "dataset.jsonl")
    return [r for r in rows if split is None or r["split"] == split]


def make_request(app: str, text: str, retriever: Any = None, version: str | None = None) -> LLMRequest:
    if app == "docsqa":
        return qa.build_request(text, retriever, version)[0]
    if app == "tickettriage":
        return tt.build_request(text, version)
    return sm.build_request(text, version)


PARAPHRASES = [lambda q: q, lambda q: q.rstrip("?").lower(), lambda q: "Can you tell me: " + q]


@dataclass
class Item:
    app: str
    ex: dict[str, Any]
    req: LLMRequest
    query: str


def stream(w: str, n: int, retriever: Any = None, seed: int = 0) -> list[Item]:
    """Zipf-like repeats over the *test* split; DocsQA repeats are reworded two times out of three."""
    app, rng = W[w], random.Random(seed)
    exs = load(app, "test")
    rng.shuffle(exs)
    weights = [1 / (i + 1) ** 0.6 for i in range(len(exs))]
    items, seen = [], set()
    for _ in range(n):
        if w == "W1":
            ex = rng.choices(exs, weights)[0]
            text = rng.choice(PARAPHRASES)(ex["input"]) if ex["id"] in seen else ex["input"]
        else:  # tickets and documents mostly arrive once; 10% are resubmitted verbatim
            fresh = [e for e in exs if e["id"] not in seen]
            ex = rng.choice(exs) if not fresh or (seen and rng.random() < 0.1) else fresh[0]
            text = ex["input"]
        seen.add(ex["id"])
        items.append(Item(app, ex, make_request(app, text, retriever), text))
    return items
