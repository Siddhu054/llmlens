"""PII / secret detection and redaction applied before storage."""
from __future__ import annotations

import hashlib
import re
from typing import Any

PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("EMAIL", re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b")),
    ("SECRET", re.compile(r"\b(?:sk|pk|ghp|gho|xox[bap]|hf)[-_][A-Za-z0-9_-]{12,}\b|\bAKIA[0-9A-Z]{16}\b")),
    ("SECRET", re.compile(r"(?i)\bbearer\s+[A-Za-z0-9._-]{16,}")),
    ("SECRET", re.compile(r"(?i)\b(?:password|passwd|api[_-]?key|secret)\s*[:=]\s*\S+")),
    ("SSN", re.compile(r"\b\d{3}-\d{2}-\d{4}\b")),
    ("CARD", re.compile(r"\b\d(?:[ -]?\d){12,15}\b")),
    ("PHONE", re.compile(r"(?<!\w)(?:\+\d{1,3}[ -]?)?(?:\(\d{3}\)|\d{3})[ -]\d{3}[ -]\d{4}\b")),
    ("IP", re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b")),
]
CONTENT_KEYS = {"prompt", "response", "query", "content", "context",
                "llmlens.prompt", "llmlens.response", "llmlens.query", "llmlens.context"}

ID_KEYS = {"trace_id", "span_id", "parent_id", "llmlens.cached_from"}  # hex ids can look like card numbers


def redact(text: str) -> str:
    for name, pat in PATTERNS:
        text = pat.sub(f"[{name}]", text)
    return text


def has_pii(text: str) -> bool:
    return any(p.search(text) for _, p in PATTERNS)


def for_storage(text: str, mode: str) -> str:
    """Apply the STORE_PROMPTS mode (full | redacted | hash)."""
    if mode == "full":
        return text
    if mode == "hash":
        return "sha256:" + hashlib.sha256(text.encode()).hexdigest()
    return redact(text)


def scrub(obj: Any, mode: str) -> Any:
    """Apply the storage mode to content-bearing keys; redact every other string unless mode is full."""
    if isinstance(obj, dict):
        return {k: v if k in ID_KEYS else for_storage(v, mode) if isinstance(v, str) and k in CONTENT_KEYS else scrub(v, mode)
                for k, v in obj.items()}
    if isinstance(obj, list):
        return [scrub(v, mode) for v in obj]
    if isinstance(obj, str) and mode != "full":
        return redact(obj)
    return obj
