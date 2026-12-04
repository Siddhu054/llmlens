"""Grade model answers by hand, one at a time, for judge calibration.

    python tools/grade_labels.py

y = the answer contains the reference fact (wording and length do not matter)
n = wrong, missing, contradicts the reference, or says it does not know
s = skip (unsure)        b = back one        q = save and quit (run again to resume)

Reads evals/docsqa/human_labels.todo.jsonl and writes evals/docsqa/human_labels.jsonl after every answer.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TODO = ROOT / "evals" / "docsqa" / "human_labels.todo.jsonl"
OUT = ROOT / "evals" / "docsqa" / "human_labels.jsonl"


def load(p: Path) -> list[dict]:
    return [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x.strip()]


def save(rows: list[dict]) -> None:
    with open(OUT, "w", encoding="utf-8", newline="\n") as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    rows = load(TODO)
    if OUT.exists():  # resume: keep labels already given
        done = load(OUT)
        if len(done) == len(rows):
            rows = done
    i = next((k for k, r in enumerate(rows) if r.get("label") is None and not r.get("skipped")), len(rows))
    while i < len(rows):
        r = rows[i]
        graded = sum(x.get("label") in (0, 1) for x in rows)
        print("\n" + "=" * 70)
        print(f"[{i + 1}/{len(rows)}]  graded so far: {graded}")
        print(f"QUESTION : {r['question']}")
        print(f"REFERENCE: {' | '.join(r['reference'])}")
        print(f"ANSWER   : {r['answer']}")
        k = input("Does the answer contain the reference fact? [y/n/s/b/q] ").strip().lower()
        if k == "q":
            break
        if k == "b":
            i = max(0, i - 1)
            continue
        if k in ("y", "n"):
            r["label"] = 1 if k == "y" else 0
            r.pop("skipped", None)
        elif k == "s":
            r["label"], r["skipped"] = None, True
        else:
            print("Type y, n, s, b or q.")
            continue
        save(rows)
        i += 1
    save(rows)
    graded = sum(x.get("label") in (0, 1) for x in rows)
    print(f"\nSaved {graded} labels to {OUT.relative_to(ROOT)}.")
    if i >= len(rows):
        print("All done. Next: python -m llmlens.cli calibrate-judge --mode replay ; python tools\\make_readme_tables.py")


if __name__ == "__main__":
    main()
