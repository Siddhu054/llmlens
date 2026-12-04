"""Pairwise judge with position swapping."""
from __future__ import annotations

import re
from typing import Any

from llmlens.config import ROOT
from llmlens.interfaces import LLMProvider, LLMRequest


class PairwiseJudge:
    def __init__(self, provider: LLMProvider, model: str, rubric: str = "evals/judge/rubrics/pairwise.md"):
        self.provider, self.model = provider, model
        self.rubric = (ROOT / rubric).read_text(encoding="utf-8").strip()

    async def _once(self, q: str, ref: str, first: str, second: str) -> str | None:
        r = await self.provider.complete(LLMRequest(messages=[
            {"role": "system", "content": self.rubric + '\nReply with only this JSON: {"reasoning": "<short>", "winner": "1" or "2" or "tie"}'},
            {"role": "user", "content": f"QUESTION: {q}\nREFERENCE: {ref}\nANSWER 1: {first}\nANSWER 2: {second}"}],
            temperature=0, max_tokens=100), self.model)
        m = re.search(r'"winner"\s*:\s*"?(1|2|tie)"?', r.text)
        return m.group(1) if m else None

    async def compare(self, q: str, ref: str, a: str, b: str) -> dict[str, Any]:
        """A win counts only when both orders agree; otherwise it is a tie and flagged inconsistent."""
        x, y = await self._once(q, ref, a, b), await self._once(q, ref, b, a)
        v1 = {"1": "a", "2": "b", "tie": "tie"}.get(x or "")
        v2 = {"1": "b", "2": "a", "tie": "tie"}.get(y or "")
        ok = v1 is not None and v2 is not None
        return {"winner": v1 if ok and v1 == v2 else "tie", "consistent": ok and v1 == v2, "valid": ok,
                "first_position_both": x == y == "1", "second_position_both": x == y == "2"}


def position_bias(results: list[dict[str, Any]]) -> dict[str, float]:
    v = [r for r in results if r["valid"]]
    n = len(v) or 1
    return {"n": len(v), "inconsistent_rate": sum(not r["consistent"] for r in v) / n,
            "first_bias_rate": sum(r["first_position_both"] for r in v) / n,
            "second_bias_rate": sum(r["second_position_both"] for r in v) / n}
