"""Semantic cache: nearest neighbour on the question, gated by a strict context key."""
from __future__ import annotations

import json
from typing import Any

from llmlens.gateway.cache.exact import digest
from llmlens.gateway.kv import VectorIndex
from llmlens.interfaces import Embedder, LLMRequest, LLMResponse


def question_of(req: LLMRequest) -> str:
    """The question is the final paragraph of the last user turn (RAG context precedes it)."""
    return req.last_user().strip().rsplit("\n\n", 1)[-1]


def context_key(req: LLMRequest, model: str, by_user: bool = False) -> str:
    """Two requests may share an answer only if everything except the question wording matches.

    If the app sends ``context_hash`` (signature of the retrieved chunks) it stands in for the
    preamble; otherwise the literal preamble is hashed.
    """
    m = req.meta
    last = req.last_user().strip()
    preamble = m.context_hash or (last.rsplit("\n\n", 1)[0] if "\n\n" in last else "")
    idx = max((i for i, x in enumerate(req.messages) if x["role"] == "user"), default=-1)
    others = [x for i, x in enumerate(req.messages) if i != idx]
    return digest([m.app_id, m.user_id if by_user else None, m.prompt_id, m.prompt_version, m.kb_version, model,
                   others, preamble, req.response_format, req.max_tokens, req.stop])[:40]


class SemanticCache:
    def __init__(self, index: VectorIndex, embedder: Embedder, threshold: float, ttl_s: int = 86400,
                 by_user: bool = False):
        self.index, self.emb, self.threshold, self.ttl_s, self.by_user = index, embedder, threshold, ttl_s, by_user

    async def lookup(self, req: LLMRequest, model: str) -> tuple[LLMResponse, dict[str, Any]] | None:
        vec = self.emb.encode([question_of(req)])[0]
        hit = await self.index.search(context_key(req, model, self.by_user), vec)
        if hit is None or hit[0] < self.threshold:
            return None
        return LLMResponse.model_validate_json(hit[1]), {"similarity": hit[0], **json.loads(hit[2])}

    async def get(self, req: LLMRequest, model: str) -> LLMResponse | None:
        h = await self.lookup(req, model)
        return h[0] if h else None

    async def put(self, req: LLMRequest, model: str, resp: LLMResponse, trace_id: str) -> None:
        q = question_of(req)
        await self.index.add(context_key(req, model, self.by_user), self.emb.encode([q])[0], resp.model_dump_json(),
                             json.dumps({"trace": trace_id, "source_query": q}), self.ttl_s)
