"""DocsQA: retrieval-augmented question answering."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from llmlens.config import ROOT
from llmlens.embeddings import get_embedder
from llmlens.gateway.cache.exact import digest
from llmlens.gateway.tokens import words
from llmlens.interfaces import Embedder, LLMRequest, RequestMeta
from llmlens.prompts.sync import load_prompt
from llmlens.sdk.client import ChatResult, GatewayClient
from llmlens.sdk.tracing import span

APP = "docsqa"
CORPUS = ROOT / "evals" / "docsqa" / "corpus.jsonl"


class Retriever:
    """Dense retrieval followed by a lexical-overlap rerank."""

    def __init__(self, docs: list[dict[str, Any]], emb: Embedder | None = None):
        self.docs, self.emb = docs, emb or get_embedder()
        self.vecs = self.emb.encode([d["text"] for d in docs])
        self.kb_version = digest([d["id"] for d in docs])[:12]

    @classmethod
    def from_file(cls, path: Path = CORPUS, emb: Embedder | None = None) -> Retriever:
        with open(path, encoding="utf-8") as f:
            return cls([json.loads(ln) for ln in f], emb)

    def dense(self, q: str, k: int = 10) -> list[tuple[dict[str, Any], float]]:
        sims = self.vecs @ self.emb.encode([q])[0]
        return [(self.docs[i], float(sims[i])) for i in np.argsort(-sims)[:k]]

    @staticmethod
    def rerank(q: str, hits: list[tuple[dict[str, Any], float]], k: int) -> list[tuple[dict[str, Any], float]]:
        qw = words(q)
        return sorted(hits, key=lambda h: -(h[1] + 0.3 * len(qw & words(h[0]["text"])) / (len(qw) or 1)))[:k]

    def search(self, q: str, k: int = 3) -> list[tuple[dict[str, Any], float]]:
        return self.rerank(q, self.dense(q), k)


def build_messages(question: str, chunks: list[str], template: str) -> list[dict[str, Any]]:
    ctx = "\n".join(f"[{i + 1}] {' '.join(c.split())}" for i, c in enumerate(chunks))
    return [{"role": "system", "content": template},
            {"role": "user", "content": f"Passages:\n{ctx}\n\nQuestion: {' '.join(question.split())}"}]


def build_request(question: str, r: Retriever, version: str | None = None, k: int = 3) -> tuple[LLMRequest, list[str]]:
    v, tpl = load_prompt(APP, version)
    hits = r.search(question, k)
    ids = [d["id"] for d, _ in hits]
    return LLMRequest(messages=build_messages(question, [d["text"] for d, _ in hits], tpl), max_tokens=64,
                      meta=RequestMeta(app_id=APP, prompt_id=APP, prompt_version=v, kb_version=r.kb_version,
                                       context_hash=digest(sorted(ids))[:16])), ids


async def answer(question: str, client: GatewayClient, r: Retriever, version: str | None = None, k: int = 3,
                 broken_retrieval: bool = False, **kw: Any) -> dict[str, Any]:
    v, tpl = load_prompt(APP, version)
    with span("app.request", kind="app", app=APP, query=question):
        with span("retrieval", kind="retrieval", app=APP) as s:
            hits = r.dense(question)
            if broken_retrieval:
                hits = [(d, 0.0) for d in r.docs[:10]]
            s.set_attribute("llmlens.chunk_ids", [d["id"] for d, _ in hits])
            s.set_attribute("llmlens.chunk_scores", [x for _, x in hits])
        with span("rerank", kind="rerank", app=APP) as s:
            hits = r.rerank(question, hits, k)
            s.set_attribute("llmlens.chunk_ids", [d["id"] for d, _ in hits])
        ids = [d["id"] for d, _ in hits]
        res: ChatResult = await client.chat(
            build_messages(question, [d["text"] for d, _ in hits], tpl), prompt_id=APP, prompt_version=v,
            context_hash=digest(sorted(ids))[:16], kb_version=r.kb_version, max_tokens=64, **kw)
        with span("postprocess", kind="postprocess", app=APP):
            text = res.text.strip()
    return {"answer": text, "contexts": [d["text"] for d, _ in hits], "chunk_ids": ids, "gateway": res.model_dump()}
