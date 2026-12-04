"""RAGAS metrics behind the Evaluator interface (lazy imports: optional dependency, shifting API)."""
from __future__ import annotations

from typing import Any

from llmlens.interfaces import EvalScore, LLMProvider, LLMRequest

METRICS = {"faithfulness": ("Faithfulness", False), "answer_relevancy": ("ResponseRelevancy", True),
           "context_precision": ("LLMContextPrecisionWithReference", False),
           "context_recall": ("LLMContextRecall", False)}


def make_llm(provider: LLMProvider, model: str) -> Any:
    """Adapt an LLMProvider to the RAGAS LLM base class, so cassettes and local models work."""
    import asyncio

    from langchain_core.outputs import Generation, LLMResult
    from ragas.llms.base import BaseRagasLLM
    from ragas.run_config import RunConfig

    class Adapter(BaseRagasLLM):
        async def agenerate_text(self, prompt: Any, n: int = 1, temperature: float | None = 0.0, stop: Any = None,
                                 callbacks: Any = None) -> LLMResult:
            r = await provider.complete(LLMRequest(messages=[{"role": "user", "content": prompt.to_string()}],
                                                   temperature=0, max_tokens=512, stop=stop), model)
            return LLMResult(generations=[[Generation(text=r.text) for _ in range(n)]])

        def generate_text(self, prompt: Any, n: int = 1, temperature: float = 0.0, stop: Any = None,
                          callbacks: Any = None) -> LLMResult:
            return asyncio.run(self.agenerate_text(prompt, n, temperature, stop))

        def is_finished(self, response: LLMResult) -> bool:
            return True

    return Adapter(run_config=RunConfig(timeout=300, max_retries=1))


def make_embeddings(embedder: Any) -> Any:
    from ragas.embeddings.base import BaseRagasEmbeddings

    class Emb(BaseRagasEmbeddings):
        def embed_query(self, text: str) -> list[float]:
            return embedder.encode([text])[0].tolist()

        def embed_documents(self, texts: list[str]) -> list[list[float]]:
            return embedder.encode(texts).tolist()

        async def aembed_query(self, text: str) -> list[float]:
            return self.embed_query(text)

        async def aembed_documents(self, texts: list[str]) -> list[list[float]]:
            return self.embed_documents(texts)

    return Emb()


class RagasEvaluator:
    def __init__(self, name: str, provider: LLMProvider, model: str, embedder: Any):
        if name not in METRICS:
            raise ValueError(f"unknown RAGAS metric {name}")
        import ragas
        import ragas.metrics as rm

        cls, needs_emb = METRICS[name]
        kw: dict[str, Any] = {"llm": make_llm(provider, model)}
        if needs_emb:
            kw["embeddings"] = make_embeddings(embedder)
        self.metric = getattr(rm, cls)(**kw)
        self.name, self.model, self.version = name, model, ragas.__version__

    async def evaluate(self, example: dict[str, Any], output: dict[str, Any]) -> EvalScore:
        from ragas.dataset_schema import SingleTurnSample

        gold = example.get("gold", "")
        sample = SingleTurnSample(user_input=str(example["input"]), response=output["answer"],
                                  retrieved_contexts=output.get("contexts", []),
                                  reference=str(gold[0] if isinstance(gold, list) and gold else gold))
        try:
            s = float(await self.metric.single_turn_ascore(sample))
        except Exception as e:  # small judges often fail the RAGAS output format: missing, not zero
            return EvalScore(name=self.name, score=None, rationale=f"{type(e).__name__}: {str(e)[:150]}",
                             judged_by=self.model)
        return EvalScore(name=self.name, score=None if s != s else s, judged_by=self.model,
                         meta={"ragas_version": self.version})
