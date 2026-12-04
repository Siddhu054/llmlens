"""Record/replay of LLM calls: deterministic, free CI."""
from __future__ import annotations

import json
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Literal

from llmlens.gateway.cache.exact import digest
from llmlens.interfaces import LLMProvider, LLMRequest, LLMResponse, ProviderError

Mode = Literal["record", "replay", "auto"]


class UnknownRequest(Exception):
    """Replay mode saw a request that was never recorded."""


def request_key(req: LLMRequest, model: str) -> str:
    """Depends only on what the model sees; app metadata does not matter."""
    return digest([model, req.messages, req.temperature, req.max_tokens, req.stop, req.seed, req.response_format,
                   req.tools, req.tool_choice])


class RecordReplayProvider:
    """``record`` always calls live; ``replay`` fails on unknown; ``auto`` replays and records misses.

    Only request hashes and responses are stored: no prompts, no keys.
    """

    def __init__(self, inner: LLMProvider | None, path: Path, mode: Mode = "replay"):
        self.inner, self.path, self.mode = inner, path, mode
        self.data: dict[str, LLMResponse] = {}
        self.live_calls = 0
        if path.exists():
            with open(path, encoding="utf-8") as f:
                for ln in f:
                    d = json.loads(ln)
                    self.data[d["key"]] = LLMResponse.model_validate(d["response"])

    async def complete(self, req: LLMRequest, model: str) -> LLMResponse:
        k = request_key(req, model)
        if self.mode != "record" and k in self.data:
            return self.data[k].model_copy(deep=True)
        if self.mode == "replay" or self.inner is None:
            raise UnknownRequest(f"no cassette entry for {model} {k[:12]} in {self.path.name}; re-record it")
        self.live_calls += 1
        r = await self.inner.complete(req, model)
        self.data[k] = r
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.path, "a", encoding="utf-8", newline="\n") as f:
            f.write(json.dumps({"key": k, "response": r.model_dump()}, sort_keys=True) + "\n")
        return r.model_copy(deep=True)

    async def stream(self, req: LLMRequest, model: str) -> AsyncIterator[str | LLMResponse]:
        r = await self.complete(req, model)
        yield r.text
        yield r


__all__ = ["Mode", "ProviderError", "RecordReplayProvider", "UnknownRequest", "request_key"]
