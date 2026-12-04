"""The compared gateway configurations."""
from __future__ import annotations

from typing import Any

from llmlens.config import load_yaml
from llmlens.gateway.cache.exact import ExactCache
from llmlens.gateway.cache.policy import CachePolicy
from llmlens.gateway.cache.semantic import SemanticCache
from llmlens.gateway.kv import MemoryKV, MemoryVectorIndex
from llmlens.gateway.pipeline import Pipeline
from llmlens.gateway.pricing import PriceBook
from llmlens.gateway.providers import ResilientProvider
from llmlens.gateway.router.cascade import CascadeRouter
from llmlens.gateway.router.learned import LearnedRouter
from llmlens.gateway.router.rules import FixedRouter, RulesRouter
from llmlens.gateway.tokens import OptimizeConfig
from llmlens.interfaces import Embedder, LLMProvider

CONFIGS = ["C0_strong", "C1_cheap", "C2_rules", "C3_learned", "C4_cascade", "C5_learned+cache", "C6_full"]
OPT = OptimizeConfig(trim_context=True, max_chunks=2, compact_prompt=True, output_control=True, max_output_tokens=64)


def build(name: str, provider: LLMProvider, strong: str, cheap: str, learned: LearnedRouter | None, emb: Embedder,
          theta: float, cascade: dict[str, Any] | None = None) -> Pipeline:
    rc = load_yaml("routing.yaml")
    router: Any = {
        "C0": lambda: FixedRouter(strong), "C1": lambda: FixedRouter(cheap), "C2": lambda: RulesRouter(rc, strong, cheap),
        "C3": lambda: learned, "C4": lambda: CascadeRouter(strong, cheap, {**rc["cascade"], **(cascade or {})}),
        "C5": lambda: learned, "C6": lambda: learned}[name[:2]]()
    if router is None:
        raise ValueError(f"{name} needs a trained router")
    caches = name[:2] in ("C5", "C6")
    # Retries/fallbacks off: a failure in the benchmark must be visible.
    return Pipeline(ResilientProvider(provider, {}, retries=0, timeout_s=600), router, PriceBook(), strong=strong, cheap=cheap,
                    exact=ExactCache(MemoryKV()) if caches else None,
                    semantic=SemanticCache(MemoryVectorIndex(), emb, theta) if caches else None,
                    policy=CachePolicy(), optimize_cfg=OPT if name.startswith("C6") else None)
