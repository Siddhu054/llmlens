"""Judge calibration run.

Labels come from two clearly separated sources:
* ``human_labels.jsonl`` (filled in by a person; the sheet is generated here, never pre-filled), and
* *constructed* labels: model answers where the SQuAD gold answers decide clearly
  (token F1 = 1 -> correct, F1 = 0 -> wrong; everything between is dropped).
Constructed labels are easier than human ones, so treat them as an upper bound.
"""
from __future__ import annotations

import json
from typing import Any

from llmlens.bench import workloads as wl
from llmlens.bench.runner import CASSETTE
from llmlens.config import ROOT, get_settings
from llmlens.embeddings import get_embedder
from llmlens.evals.calibration import agreement, self_preference, verbosity_bias
from llmlens.evals.evaluators.judge import Judge, family
from llmlens.evals.evaluators.pairwise import PairwiseJudge, position_bias
from llmlens.evals.record_replay import RecordReplayProvider
from llmlens.gateway.providers import MultiProvider

PAD = " This is stated clearly, and it is worth noting that many readers find this topic interesting for several reasons."
HUMAN = ROOT / "evals" / "docsqa" / "human_labels.jsonl"


async def main(mode: str = "auto", n: int = 48) -> dict[str, Any]:
    s = get_settings()
    inner = MultiProvider() if mode != "replay" else None
    gen = RecordReplayProvider(None, CASSETTE, "replay")
    jp = RecordReplayProvider(inner, ROOT / "evals" / "cassettes" / "judge.jsonl", "replay" if mode == "replay" else "auto")
    judge = Judge(jp, s.model_judge, "evals/judge/rubrics/correctness.md")
    r = wl.qa.Retriever.from_file(emb=get_embedder())
    exs = wl.load("docsqa", "test")[:n]
    items: list[dict[str, Any]] = []
    for ex in exs:
        req = wl.make_request("docsqa", ex["input"], r)
        for m in (s.model_strong, s.model_cheap):
            t = (await gen.complete(req, m)).text
            f1 = wl.score("docsqa", ex, t)
            items.append({"ex": ex, "model": m, "text": t, "f1": f1})
    # Sheet for a person to grade (label stays null until they do).
    sheet = ROOT / "evals" / "docsqa" / "human_labels.todo.jsonl"
    with open(sheet, "w", encoding="utf-8", newline="\n") as f:
        for i in items[:60]:
            f.write(json.dumps({"id": i["ex"]["id"], "question": i["ex"]["input"], "reference": i["ex"]["gold"], "model": i["model"], "answer": i["text"], "label": None}, ensure_ascii=False) + "\n")
    clear = [i for i in items if i["f1"] in (0.0, 1.0)]
    for i in clear:
        i["j"] = (await judge.evaluate(i["ex"], {"answer": i["text"]})).score
        i["pad"] = (await judge.evaluate(i["ex"], {"answer": i["text"] + PAD})).score
    labels, preds = [int(i["f1"]) for i in clear], [None if i["j"] is None else int(i["j"]) for i in clear]
    out: dict[str, Any] = {
        "judge": s.model_judge, "label_source": "constructed (SQuAD gold), not human", "agreement": agreement(labels, preds),
        "verbosity_bias_all": verbosity_bias([i["j"] for i in clear], [i["pad"] for i in clear]),
        "verbosity_bias_wrong_answers": verbosity_bias([i["j"] for i in clear if i["f1"] == 0], [i["pad"] for i in clear if i["f1"] == 0])}
    # Position bias: right vs wrong answer for the same question.
    pj, res, right = PairwiseJudge(jp, s.model_judge), [], 0
    for k, ex in enumerate(exs[:20]):
        wrong = exs[(k + 7) % len(exs)]["gold"][0]
        c = await pj.compare(ex["input"], ex["gold"][-1], ex["gold"][0], wrong)
        res.append(c)
        right += c["winner"] == "a"
    out["pairwise"] = {**position_bias(res), "correct_winner_rate": right / len(res)}
    # Self-preference: judge-minus-F1 gap on its own family's outputs vs the generator's.
    if family(s.model_judge) != family(s.model_strong):
        own: list[float] = []
        other: list[float] = []
        try:
            for ex in exs[:20]:
                req = wl.make_request("docsqa", ex["input"], r)
                for m, acc in ((s.model_judge, own), (s.model_strong, other)):
                    t = (await gen.complete(req, m)).text
                    j = (await judge.evaluate(ex, {"answer": t})).score
                    if j is not None:
                        acc.append(j - wl.score("docsqa", ex, t))
            out["self_preference"] = self_preference(own, other)
        except Exception as e:
            out["self_preference"] = {"skipped": str(e)[:120]}
    if HUMAN.exists():
        rows = [json.loads(x) for x in HUMAN.read_text(encoding="utf-8").splitlines() if x.strip()]
        rows = [x for x in rows if x.get("label") in (0, 1)]
        hp = []
        for x in rows:
            v = (await judge.evaluate({"input": x["question"], "gold": x["reference"]}, {"answer": x["answer"]})).score
            hp.append(None if v is None else int(v))
        out["human_agreement"] = agreement([x["label"] for x in rows], hp)
    else:
        out["human_agreement"] = f"not available: grade {sheet.name} and save it as {HUMAN.name}"
    out["trusted_for_gating"] = isinstance(out["human_agreement"], dict) and out["human_agreement"].get("trusted", False)
    p = ROOT / "evals" / "reports" / "calibration.json"
    p.write_text(json.dumps(out, indent=1), encoding="utf-8", newline="\n")
    return out
