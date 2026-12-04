"""Build the evaluation datasets. Deterministic given the seed.

* DocsQA: SQuAD v1.1 validation (CC BY-SA 4.0): human questions, human answer spans, gold passages.
* TicketTriage: fully synthetic tickets from templates, so labels are known by construction.
* Summarizer: DialogSum test split (check its licence before any commercial use).
* Semantic cache tuning: Quora duplicates pairs, kept in data/raw only.
"""
from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"


def write(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    print(f"{path.relative_to(ROOT)}: {len(rows)}")


def split_of(i: int, n: int) -> str:
    """40% train, 20% validation, 40% test."""
    return "train" if i < 0.4 * n else "val" if i < 0.6 * n else "test"


def docsqa(n: int, n_passages: int, seed: int) -> None:
    from datasets import load_dataset

    ds = load_dataset("rajpurkar/squad", split="validation")
    rng = random.Random(seed)
    by_ctx: dict[str, list[Any]] = defaultdict(list)
    title: dict[str, str] = {}
    for x in ds:
        if len(x["context"].split()) <= 140:  # keep prompts small enough for a 4 GB GPU
            by_ctx[x["context"]].append(x)
            title[x["context"]] = x["title"]
    ctxs = sorted(by_ctx)
    rng.shuffle(ctxs)
    ctxs = ctxs[:n_passages]
    ids = {c: f"p{i:04d}" for i, c in enumerate(ctxs)}
    write(ROOT / "evals/docsqa/corpus.jsonl", [{"id": ids[c], "title": title[c], "text": c} for c in ctxs])
    # Up to 2 questions per passage; passages (not questions) are assigned to splits, so no leakage.
    rows: list[dict[str, Any]] = []
    for i, c in enumerate(ctxs):
        for q in by_ctx[c][:2]:
            rows.append({"input": " ".join(q["question"].split()), "gold": sorted(set(q["answers"]["text"])),
                         "gold_chunk": ids[c], "split": split_of(i, len(ctxs))})
    rng.shuffle(rows)
    keep: list[dict[str, Any]] = []
    want = {"train": 0.4 * n, "val": 0.2 * n, "test": 0.4 * n}
    got: dict[str, int] = defaultdict(int)
    for r in rows:
        if got[r["split"]] < want[r["split"]]:
            got[r["split"]] += 1
            keep.append(r)
    write(ROOT / "evals/docsqa/dataset.jsonl", [{"id": f"qa{i:04d}", **r} for i, r in enumerate(keep)])


PRODUCTS = ["Aurora Headphones", "Zephyr Lamp", "Nimbus Backpack", "Quartz Watch", "Echo Kettle", "Pioneer Tent",
            "Vector Keyboard", "Lumen Projector", "Atlas Blender", "Orbit Router"]
TPL: dict[str, list[str]] = {
    "billing": ["I was charged twice for the {p}{o}.", "The invoice for the {p}{o} shows the wrong amount.",
                "Why is there an extra fee on my bill for the {p}{o}?", "My card statement does not match the price of the {p}{o}."],
    "shipping": ["The {p}{o} has not arrived.", "Tracking for the {p}{o} has not moved in a week.",
                 "The courier left the {p}{o} at the wrong address.", "Where is my {p}{o}? It is late."],
    "technical": ["The {p}{o} will not turn on.", "The {p}{o} keeps disconnecting every few minutes.",
                  "After the update the {p}{o} shows an error code.", "The {p}{o} makes a loud noise and stops working."],
    "account": ["I cannot sign in to see my {p}{o}.", "I need to change the email address on my profile where I registered the {p}{o}.",
                "Someone changed my login details after I bought the {p}{o}.", "Please delete my profile; I only used it for the {p}{o}."],
    "refund": ["I returned the {p}{o} and want my money back.", "I would like to send the {p}{o} back for a refund.",
               "You promised to reimburse me for the {p}{o}.", "The {p}{o} is not what I expected, I want to return it and be refunded."],
}
HIGH = ["I cannot work until this is solved.", "I need this before Friday.", "I think this is fraud.", "The deadline is in two days."]
LOW = ["No rush, it is only a question.", "Just some feedback for your team.", "I am only asking out of curiosity."]
MED = ["Can you look into it?", "Thanks for checking.", "I hope you can help."]
NOISE = ["Hi there,", "Hello team,", "Good morning.", "I have been a customer for years.", "My neighbour has the same one.",
         "I already read the help page."]


def tickets(n: int, seed: int) -> None:
    rng = random.Random(seed)
    rows: list[dict[str, Any]] = []
    seen: set[str] = set()
    while len(rows) < n:
        cat = rng.choice(list(TPL))
        pri = rng.choice(["high", "medium", "low"])
        prod = rng.choice(PRODUCTS)
        oid = f"ORD-{rng.randint(10000, 99999)}" if rng.random() < 0.6 else None
        o = "" if oid is None else rng.choice([f" ({oid})", f" from {oid}", f", order {oid},"])
        parts = [rng.choice(TPL[cat]).format(p=prod, o=o), rng.choice({"high": HIGH, "low": LOW, "medium": MED}[pri])]
        if rng.random() < 0.5:
            parts.insert(0, rng.choice(NOISE))
        if rng.random() < 0.3:
            parts.append(rng.choice(NOISE[3:]))
        t = " ".join(parts).replace(",.", ".")
        if t in seen:
            continue
        seen.add(t)
        rows.append({"input": t, "gold": {"category": cat, "priority": pri, "order_id": oid, "product": prod}})
    write(ROOT / "evals/tickettriage/dataset.jsonl",
          [{"id": f"tt{i:04d}", **r, "split": split_of(i, n)} for i, r in enumerate(rows)])


def summaries(n: int, seed: int) -> None:
    from datasets import load_dataset

    ds = load_dataset("knkarthick/dialogsum", split="test")
    groups: dict[str, list[Any]] = defaultdict(list)
    for x in ds:  # the test split has three reference summaries per dialogue
        groups[x["dialogue"]].append(x["summary"])
    ds_ = sorted(d for d in groups if len(d.split()) <= 260)
    random.Random(seed).shuffle(ds_)
    write(ROOT / "evals/summarizer/dataset.jsonl",
          [{"id": f"sm{i:04d}", "input": d, "gold": groups[d], "split": split_of(i, n)} for i, d in enumerate(ds_[:n])])


def quora(n: int, seed: int) -> None:
    from datasets import load_dataset

    ds = load_dataset("sentence-transformers/quora-duplicates", "pair-class", split="train")
    rng = random.Random(seed)
    idx = rng.sample(range(len(ds)), n)
    write(RAW / "quora_pairs.jsonl",
          [{"a": ds[i]["sentence1"], "b": ds[i]["sentence2"], "same": int(ds[i]["label"]),
            "split": "val" if k < n // 2 else "test"} for k, i in enumerate(idx)])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="")
    ap.add_argument("--qa", type=int, default=250)
    ap.add_argument("--tickets", type=int, default=250)
    ap.add_argument("--summaries", type=int, default=100)
    a = ap.parse_args()
    jobs = {"tickets": lambda: tickets(a.tickets, 1), "docsqa": lambda: docsqa(a.qa, 250, 1),
            "summaries": lambda: summaries(a.summaries, 1), "quora": lambda: quora(8000, 1)}
    for k, fn in jobs.items():
        if not a.only or k in a.only.split(","):
            fn()
