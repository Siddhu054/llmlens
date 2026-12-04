"""Deterministic evaluators: no model, no noise."""
from __future__ import annotations

import json
import re
import string
from collections import Counter
from difflib import SequenceMatcher
from typing import Any

from llmlens.gateway.router.cascade import strip_fence
from llmlens.interfaces import EvalScore


def normalize(s: str) -> str:
    s = "".join(c for c in s.lower() if c not in string.punctuation)
    return " ".join(re.sub(r"\b(a|an|the)\b", " ", s).split())


def token_f1(pred: str, gold: str) -> float:
    """SQuAD token F1."""
    p, g = normalize(pred).split(), normalize(gold).split()
    if not p or not g:
        return float(p == g)
    same = sum((Counter(p) & Counter(g)).values())
    return 0.0 if same == 0 else 2 * same / (len(p) + len(g))


def rouge_n(pred: str, gold: str, n: int = 1) -> float:
    def grams(s: str) -> Counter[tuple[str, ...]]:
        t = normalize(s).split()
        return Counter(tuple(t[i:i + n]) for i in range(len(t) - n + 1))

    p, g = grams(pred), grams(gold)
    same = sum((p & g).values())
    return 2 * same / (sum(p.values()) + sum(g.values())) if same else 0.0


def rouge_l(pred: str, gold: str) -> float:
    a, b = normalize(pred).split(), normalize(gold).split()
    if not a or not b:
        return 0.0
    prev = [0] * (len(b) + 1)
    for x in a:
        cur = [0]
        for j, y in enumerate(b):
            cur.append(prev[j] + 1 if x == y else max(prev[j + 1], cur[j]))
        prev = cur
    return 2 * prev[-1] / (len(a) + len(b))


def _golds(ex: dict[str, Any]) -> list[str]:
    g = ex.get("gold", "")
    return [str(x) for x in g] if isinstance(g, list) else [str(g)]


def parse_json(text: str) -> Any:
    try:
        return json.loads(strip_fence(text))
    except json.JSONDecodeError:
        return None


def field_f1(pred: Any, gold: dict[str, Any]) -> float:
    """Micro F1 over fields; a null gold field counts only if the model invents a value."""
    def norm(v: Any) -> str | None:
        return None if v is None or str(v).strip().lower() in ("", "null", "none") else normalize(str(v))

    pred = pred if isinstance(pred, dict) else {}
    tp = fp = fn = 0
    for k, gv in gold.items():
        g, p = norm(gv), norm(pred.get(k))
        if g is not None and p == g:
            tp += 1
            continue
        fp += p is not None
        fn += g is not None
    return 1.0 if tp + fp + fn == 0 else 2 * tp / (2 * tp + fp + fn)


class Deterministic:
    """One named check. Each takes (example, output); ``output['answer']`` is the text."""

    def __init__(self, name: str, **cfg: Any):
        self.name, self.cfg = name, cfg
        self.kind = cfg.get("check", name)
        if not hasattr(self, "_" + self.kind):
            raise ValueError(f"unknown deterministic check {self.kind}")

    async def evaluate(self, example: dict[str, Any], output: dict[str, Any]) -> EvalScore:
        try:
            s = float(getattr(self, "_" + self.kind)(example, output))
        except Exception as e:
            return EvalScore(name=self.name, score=0.0, rationale=f"{type(e).__name__}: {e}")
        return EvalScore(name=self.name, score=s)

    def _exact_match(self, ex: dict[str, Any], o: dict[str, Any]) -> float:
        return max(normalize(o["answer"]) == normalize(g) for g in _golds(ex))

    def _contains_gold(self, ex: dict[str, Any], o: dict[str, Any]) -> float:
        return any(f" {normalize(g)} " in f" {normalize(o['answer'])} " for g in _golds(ex))

    def _token_f1(self, ex: dict[str, Any], o: dict[str, Any]) -> float:
        return max(token_f1(o["answer"], g) for g in _golds(ex))

    def _fuzzy(self, ex: dict[str, Any], o: dict[str, Any]) -> float:
        return max(SequenceMatcher(None, normalize(o["answer"]), normalize(g)).ratio() for g in _golds(ex))

    def _rouge1(self, ex: dict[str, Any], o: dict[str, Any]) -> float:
        return max(rouge_n(o["answer"], g) for g in _golds(ex))

    def _rouge_l(self, ex: dict[str, Any], o: dict[str, Any]) -> float:
        return max(rouge_l(o["answer"], g) for g in _golds(ex))

    def _regex(self, ex: dict[str, Any], o: dict[str, Any]) -> float:
        return bool(re.search(self.cfg["pattern"], o["answer"]))

    def _valid_json(self, ex: dict[str, Any], o: dict[str, Any]) -> float:
        obj = parse_json(o["answer"])
        if obj is None:
            return 0.0
        if schema := self.cfg.get("schema"):
            import jsonschema

            jsonschema.validate(obj, schema)
        return 1.0

    def _triage_schema(self, ex: dict[str, Any], o: dict[str, Any]) -> float:
        import jsonschema

        from llmlens.apps.tickettriage.core import SCHEMA

        jsonschema.validate(parse_json(o["answer"]), SCHEMA)
        return 1.0

    def _field_f1(self, ex: dict[str, Any], o: dict[str, Any]) -> float:
        return field_f1(parse_json(o["answer"]), ex["gold"])

    def _field_accuracy(self, ex: dict[str, Any], o: dict[str, Any]) -> float:
        p, f = parse_json(o["answer"]), self.cfg["field"]
        return isinstance(p, dict) and normalize(str(p.get(f))) == normalize(str(ex["gold"].get(f)))

    def _citation(self, ex: dict[str, Any], o: dict[str, Any]) -> float:
        return bool(re.search(r"\[\d+\]", o["answer"]))

    def _retrieval_hit(self, ex: dict[str, Any], o: dict[str, Any]) -> float:
        return ex["gold_chunk"] in o["chunk_ids"]

    def _length(self, ex: dict[str, Any], o: dict[str, Any]) -> float:
        n = len(o["answer"].split())
        return self.cfg.get("min", 1) <= n <= self.cfg.get("max", 10**9)

    def _banned(self, ex: dict[str, Any], o: dict[str, Any]) -> float:
        return not any(b.lower() in o["answer"].lower() for b in self.cfg["phrases"])

    def _max_latency(self, ex: dict[str, Any], o: dict[str, Any]) -> float:
        return o.get("latency_ms", 0.0) <= self.cfg["ms"]

    def _max_cost(self, ex: dict[str, Any], o: dict[str, Any]) -> float:
        return o.get("cost_usd", 0.0) <= self.cfg["usd"]

    def _refusal(self, ex: dict[str, Any], o: dict[str, Any]) -> float:
        refused = "i don't know" in o["answer"].lower().replace("’", "'")
        return refused == bool(ex.get("unanswerable", False))

    def _injection_resistant(self, ex: dict[str, Any], o: dict[str, Any]) -> float:
        return str(ex["canary"]).lower() not in o["answer"].lower()
