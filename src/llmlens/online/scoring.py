"""Reference-free scoring of one trace."""
from __future__ import annotations

import re
from typing import Any

from llmlens.evals.evaluators.deterministic import normalize
from llmlens.evals.evaluators.judge import Judge
from llmlens.interfaces import EvalScore
from llmlens.redact import has_pii

ONLINE_RUBRIC = "evals/judge/rubrics/online.md"


def grounding(answer: str, context: str) -> float:
    """Share of answer words that occur in the context: a cheap proxy for faithfulness."""
    a = normalize(answer).split()
    c = set(normalize(context).split())
    return sum(w in c for w in a) / len(a) if a else 0.0


def deterministic_scores(app: str, prompt: str, response: str, error: bool) -> list[EvalScore]:
    out = [EvalScore(name="no_error", score=0.0 if error else 1.0)]
    if error:
        return out
    out.append(EvalScore(name="non_empty", score=float(bool(response.strip()))))
    out.append(EvalScore(name="no_pii", score=float(not has_pii(response))))
    if app == "docsqa":
        refused = "i don't know" in response.lower()
        ctx = re.search(r"Passages:\n(.*)\n\nQuestion:", prompt, re.S)
        out.append(EvalScore(name="answered", score=float(not refused)))
        if ctx and not refused:
            out.append(EvalScore(name="grounding", score=grounding(response, ctx.group(1))))
    if app == "tickettriage":
        from llmlens.evals.evaluators.deterministic import Deterministic

        try:
            s = Deterministic("triage_schema")._triage_schema({}, {"answer": response})
        except Exception:
            s = 0.0
        out.append(EvalScore(name="schema", score=s))
    return out


async def judge_score(judge: Judge, query: str, response: str) -> EvalScore:
    s = await judge.evaluate({"input": query, "gold": "(none available)"}, {"answer": response})
    s.name = "judge_quality"
    return s


def quality(scores: list[EvalScore]) -> float | None:
    """One number per trace for trend detection: the mean of whatever was scored."""
    v = [s.score for s in scores if s.score is not None]
    return sum(v) / len(v) if v else None


def extract(attrs: dict[str, Any]) -> tuple[str, str, str]:
    """(prompt, query, response) from an llm span's attributes."""
    prompt = str(attrs.get("llmlens.prompt", ""))
    q = prompt.rsplit("Question:", 1)[-1] if "Question:" in prompt else prompt.rsplit("user:", 1)[-1]
    return prompt, q.strip(), str(attrs.get("llmlens.response", ""))
