"""Exact cache: hash of everything that can change the answer, namespaced by app."""
from __future__ import annotations

import hashlib
import json

from llmlens.gateway.kv import KV
from llmlens.interfaces import LLMRequest, LLMResponse


def digest(obj: object) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, default=str).encode()).hexdigest()


def exact_key(req: LLMRequest, model: str, by_user: bool = False) -> str:
    norm = [{**m, "content": m["content"].strip() if isinstance(m.get("content"), str) else m.get("content")}
            for m in req.messages]
    m = req.meta
    return "cache:exact:" + digest([
        m.app_id, m.user_id if by_user else None, model, norm, req.temperature, req.max_tokens, req.stop, req.seed,
        req.response_format, req.tools, req.tool_choice, m.prompt_id, m.prompt_version, m.kb_version, m.context_hash])


class ExactCache:
    def __init__(self, kv: KV, ttl_s: int = 86400, by_user: bool = False):
        self.kv, self.ttl_s, self.by_user = kv, ttl_s, by_user

    async def get(self, req: LLMRequest, model: str) -> LLMResponse | None:
        v = await self.kv.get(exact_key(req, model, self.by_user))
        return LLMResponse.model_validate_json(json.loads(v)["resp"]) if v else None

    async def put(self, req: LLMRequest, model: str, resp: LLMResponse, trace_id: str) -> None:
        await self.kv.set(exact_key(req, model, self.by_user),
                          json.dumps({"resp": resp.model_dump_json(), "trace": trace_id}), self.ttl_s)
