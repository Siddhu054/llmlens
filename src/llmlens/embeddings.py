"""Embedders: bge-small (real) and a deterministic hashing embedder (offline tests)."""
from __future__ import annotations

import re
import zlib
from functools import lru_cache

import numpy as np

from llmlens.config import get_settings
from llmlens.interfaces import Embedder


class HashEmbedder:
    dim = 384

    def encode(self, texts: list[str]) -> np.ndarray:
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for i, t in enumerate(texts):
            toks = re.findall(r"[a-z0-9]+", t.lower())
            for g in toks + [a + "_" + b for a, b in zip(toks, toks[1:], strict=False)]:
                h = zlib.crc32(g.encode())
                out[i, h % self.dim] += 1.0 if h & 0x10000 else -1.0
        n = np.linalg.norm(out, axis=1, keepdims=True)
        return out / np.where(n == 0, 1, n)


class BGEEmbedder:
    dim = 384

    def __init__(self, name: str):
        from sentence_transformers import SentenceTransformer

        self.m = SentenceTransformer(name, device="cpu")

    def encode(self, texts: list[str]) -> np.ndarray:
        return np.asarray(self.m.encode(texts, normalize_embeddings=True, batch_size=32, show_progress_bar=False),
                          dtype=np.float32)


@lru_cache
def get_embedder() -> Embedder:
    s = get_settings()
    return BGEEmbedder(s.embedding_model) if s.embedder == "bge" else HashEmbedder()
