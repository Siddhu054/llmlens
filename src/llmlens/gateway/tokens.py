"""Token counting and the (individually switchable) token optimizations."""
from __future__ import annotations

import re
from typing import Any

from pydantic import BaseModel

from llmlens.interfaces import LLMRequest, content_text


def count_text(text: str, exact: bool = False) -> int:
    """Estimate tokens. ``exact`` uses tiktoken (may need a one-off download).

    The estimate drives routing and pre-checks only; billing uses provider-reported usage.
    """
    if exact:
        try:
            import tiktoken

            return len(tiktoken.get_encoding("cl100k_base").encode(text))
        except Exception:  # offline and vocabulary not cached
            pass
    return len(re.findall(r"\w{1,6}|[^\w\s]", text))


def count_messages(messages: list[dict[str, Any]]) -> int:
    return sum(4 + count_text(content_text(m.get("content"))) for m in messages) + 2


class OptimizeConfig(BaseModel):
    trim_context: bool = False
    max_chunks: int = 2
    min_overlap: float = 0.0
    compact_prompt: bool = False
    output_control: bool = False
    max_output_tokens: int = 64
    max_history_turns: int | None = None


CHUNK_RE = re.compile(r"(?m)^\[\d+\] ")
_STOP = set("a an the of in on to is are was were what which who when where how did do does for and or by with "
            "from at as it its that this be".split())


def words(text: str) -> set[str]:
    return {w for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in _STOP}


def trim_context(text: str, query: str, max_chunks: int, min_overlap: float = 0.0) -> str:
    """Deduplicate and keep the top chunks of a ``[n] chunk`` block, ranked by query-word overlap.

    Text before the first marker and after the final blank line (the question) is preserved.
    """
    m0 = CHUNK_RE.search(text)
    if not m0:
        return text
    head, body = text[: m0.start()], text[m0.start():]
    cut = body.rfind("\n\n")
    tail = body[cut:] if cut != -1 else ""
    body = body[:cut] if cut != -1 else body
    parts = [p.strip() for p in CHUNK_RE.split(body) if p.strip()]
    q = words(query)
    seen: set[str] = set()
    scored: list[tuple[float, int, str]] = []
    for i, p in enumerate(parts):
        key = re.sub(r"\W+", " ", p.lower()).strip()
        if key in seen:
            continue
        seen.add(key)
        scored.append((len(q & words(p)) / (len(q) or 1), i, p))
    best = sorted(scored, key=lambda s: (-s[0], s[1]))[:max_chunks]
    best = [b for n, b in enumerate(best) if n == 0 or b[0] >= min_overlap]  # never drop the best one
    kept = sorted(best, key=lambda s: s[1])
    return head + "\n".join(f"[{n + 1}] {p}" for n, (_, _, p) in enumerate(kept)) + tail


def compact(text: str) -> str:
    """Remove whitespace runs, duplicate lines and politeness filler from instructions."""
    text = re.sub(r"(?i)\b(please|kindly|make sure to|be sure to|it is important that you|very carefully)\s+", "", text)
    out: list[str] = []
    seen: set[str] = set()
    for line in (re.sub(r"[ \t]+", " ", ln).strip() for ln in text.splitlines()):
        if line and line not in seen:
            seen.add(line)
            out.append(line)
    return "\n".join(out)


def optimize(req: LLMRequest, cfg: OptimizeConfig) -> tuple[LLMRequest, list[str]]:
    """Return an optimized copy of the request and the techniques that changed it."""
    applied: list[str] = []
    msgs = [dict(m) for m in req.messages]
    update: dict[str, Any] = {}
    if cfg.max_history_turns is not None:
        sys_msgs = [m for m in msgs if m["role"] == "system"]
        rest = [m for m in msgs if m["role"] != "system"]
        if len(rest) > cfg.max_history_turns:
            old, rest = rest[: -cfg.max_history_turns], rest[-cfg.max_history_turns:]
            note = "Earlier conversation: " + " | ".join(content_text(m.get("content"))[:120] for m in old)
            msgs = [*sys_msgs, {"role": "system", "content": note}, *rest]
            applied.append("history")
    if cfg.trim_context:
        for m in msgs:
            if m["role"] == "user" and isinstance(m.get("content"), str):
                new = trim_context(m["content"], m["content"].rsplit("\n\n", 1)[-1], cfg.max_chunks, cfg.min_overlap)
                if new != m["content"]:
                    m["content"] = new
                    applied.append("trim_context")
    if cfg.compact_prompt:
        for m in msgs:
            if m["role"] == "system":
                new = compact(content_text(m["content"]))
                if new != m["content"]:
                    m["content"] = new
                    applied.append("compact_prompt")
    if cfg.output_control:
        cap = min(req.max_tokens or cfg.max_output_tokens, cfg.max_output_tokens)
        if cap != req.max_tokens:
            update["max_tokens"] = cap
            applied.append("output_control")
    update["messages"] = msgs
    return req.model_copy(update=update), applied
