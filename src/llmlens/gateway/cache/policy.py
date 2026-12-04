"""What is safe to cache."""
from __future__ import annotations

import re
from typing import Any

from llmlens.config import load_yaml
from llmlens.interfaces import LLMRequest, LLMResponse
from llmlens.redact import has_pii


class CachePolicy:
    def __init__(self, cfg: dict[str, Any] | None = None):
        c = cfg if cfg is not None else load_yaml("cache.yaml")["policy"]
        self.max_temperature = c.get("max_temperature", 0.3)
        self.cache_tool_calls = c.get("cache_tool_calls", False)
        self.by_user = c.get("namespace_by_user", False)
        self.time_re = [re.compile(p, re.I) for p in c.get("time_sensitive_patterns", [])]
        self.pers_re = [re.compile(p, re.I) for p in c.get("personal_patterns", [])]

    def request_ok(self, req: LLMRequest) -> tuple[bool, str]:
        if req.meta.no_cache:
            return False, "no-cache"
        if req.temperature > self.max_temperature:
            return False, "temperature"
        if req.tools and not self.cache_tool_calls:
            return False, "tools"
        last = req.last_user()
        # PII anywhere in the turn; wording patterns only in the question (RAG context mentions dates freely).
        q = last.strip().rsplit("\n\n", 1)[-1]
        if has_pii(last):
            return False, "pii"
        if any(p.search(q) for p in self.time_re):
            return False, "time-sensitive"
        if any(p.search(q) for p in self.pers_re):
            return False, "personalised"
        return True, "ok"

    def response_ok(self, resp: LLMResponse) -> tuple[bool, str]:
        if resp.tool_calls:
            return False, "tool_calls"
        if resp.finish_reason not in ("stop", "length") or not resp.text.strip():
            return False, "incomplete"
        if has_pii(resp.text):
            return False, "pii"
        return True, "ok"
