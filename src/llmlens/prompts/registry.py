"""Prompt registry: immutable content-hashed versions, labels, diffs."""
from __future__ import annotations

import difflib
import hashlib
import re
from typing import Any

from sqlalchemy import select

from llmlens.ingest.models import Prompt, PromptVersion
from llmlens.ingest.store import SqlTraceStore

LABELS = ("dev", "staging", "prod")


def content_hash(template: str) -> str:
    return hashlib.sha256(template.strip().encode()).hexdigest()


def variables(template: str) -> list[str]:
    return sorted(set(re.findall(r"\{\{\s*(\w+)\s*\}\}", template)))


def render(template: str, **kw: Any) -> str:
    missing = set(variables(template)) - set(kw)
    if missing:
        raise KeyError(f"missing prompt variables: {sorted(missing)}")
    return re.sub(r"\{\{\s*(\w+)\s*\}\}", lambda m: str(kw[m.group(1)]), template)


class PromptRegistry:
    def __init__(self, store: SqlTraceStore):
        self.store = store

    def register(self, name: str, version: str, template: str, labels: list[str] | None = None,
                 created_by: str = "git", changelog: str = "") -> PromptVersion:
        h = content_hash(template)
        with self.store.session.begin() as db:
            if db.get(Prompt, name) is None:
                db.add(Prompt(name=name))
                db.flush()
            vs = list(db.scalars(select(PromptVersion).where(PromptVersion.name == name).order_by(PromptVersion.id)))
            old = next((v for v in vs if v.version == version), None)
            if old:
                if old.content_hash != h:
                    raise ValueError(f"{name}@{version} is immutable: content changed; create a new version")
                return old
            pv = PromptVersion(name=name, version=version, template=template, content_hash=h,
                               variables=variables(template), labels=[], created_by=created_by, changelog=changelog,
                               diff_from=vs[-1].version if vs else None)
            db.add(pv)
        for lb in labels or []:
            self.label(name, version, lb)
        return self.get(name, version=version)

    def versions(self, name: str) -> list[PromptVersion]:
        with self.store.session() as db:
            return list(db.scalars(select(PromptVersion).where(PromptVersion.name == name).order_by(PromptVersion.id)))

    def names(self) -> list[str]:
        with self.store.session() as db:
            return list(db.scalars(select(Prompt.name).order_by(Prompt.name)))

    def get(self, name: str, label: str = "prod", version: str | None = None) -> PromptVersion:
        for v in self.versions(name):
            if (version and v.version == version) or (version is None and label in v.labels):
                return v
        raise KeyError(f"no prompt {name} with {version or label}")

    def label(self, name: str, version: str, label: str) -> None:
        """Move a label to this version (a label points at exactly one version)."""
        if label not in LABELS:
            raise ValueError(f"unknown label {label}")
        self.get(name, version=version)
        with self.store.session.begin() as db:
            for v in db.scalars(select(PromptVersion).where(PromptVersion.name == name)):
                ls = [x for x in v.labels if x != label]
                v.labels = [*ls, label] if v.version == version else ls

    def mark_gate(self, name: str, version: str, passed: bool) -> None:
        with self.store.session.begin() as db:
            v = db.scalars(select(PromptVersion).where(PromptVersion.name == name, PromptVersion.version == version)).one()
            v.gate_passed = int(passed)

    def promote(self, name: str, version: str, label: str = "prod") -> None:
        """Promotion to prod requires the eval gate to have passed on this exact version."""
        if label == "prod" and not self.get(name, version=version).gate_passed:
            raise PermissionError(f"{name}@{version} has not passed the eval gate")
        self.label(name, version, label)

    def diff(self, name: str, a: str, b: str) -> str:
        x, y = self.get(name, version=a).template, self.get(name, version=b).template
        return "\n".join(difflib.unified_diff(x.splitlines(), y.splitlines(), a, b, lineterm=""))
