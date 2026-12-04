"""Load prompt files from Git and sync them to the registry.

Files: ``prompts/<name>/<version>.md``, optional YAML front matter with ``changelog``.
``prompts/<name>/labels.yaml`` maps label -> version.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml

from llmlens.config import ROOT
from llmlens.prompts.registry import PromptRegistry

PROMPTS = ROOT / "prompts"


def parse(text: str) -> tuple[dict[str, Any], str]:
    if text.startswith("---\n"):
        head, body = text[4:].split("\n---\n", 1)
        return yaml.safe_load(head) or {}, body.strip()
    return {}, text.strip()


@lru_cache
def load_prompt(name: str, version: str | None = None, label: str = "prod", root: Path = PROMPTS) -> tuple[str, str]:
    """(version, template) straight from files: what apps use so they do not depend on the registry."""
    if version is None:
        labels = yaml.safe_load((root / name / "labels.yaml").read_text(encoding="utf-8"))
        version = str(labels[label])
    return version, parse((root / name / f"{version}.md").read_text(encoding="utf-8"))[1]


def sync(reg: PromptRegistry, root: Path = PROMPTS, label: str | None = None) -> list[str]:
    """Register all versions; with ``label`` the file-labelled prod candidate also gets that label."""
    done = []
    for d in sorted(p for p in root.iterdir() if p.is_dir()):
        for f in sorted(d.glob("*.md")):
            meta, body = parse(f.read_text(encoding="utf-8"))
            reg.register(d.name, f.stem, body, changelog=str(meta.get("changelog", "")))
            done.append(f"{d.name}@{f.stem}")
        lf = d / "labels.yaml"
        labels = yaml.safe_load(lf.read_text(encoding="utf-8")) if lf.exists() else {}
        for lb, v in labels.items():
            # prod moves only through promote(); the first sync bootstraps it.
            has = any(lb in x.labels for x in reg.versions(d.name))
            if lb != "prod" or not has:
                reg.label(d.name, str(v), lb)
        if label and labels.get("prod"):
            reg.label(d.name, str(labels["prod"]), label)
    return done
