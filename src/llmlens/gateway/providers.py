"""LLM providers: mock, LiteLLM, local, plus the resilient wrapper (timeout, retry, breaker, fallback)."""
from __future__ import annotations

import asyncio
import hashlib
import json
import random
import time
from collections.abc import AsyncIterator, Callable
from typing import Any

from llmlens.gateway.tokens import count_messages, count_text
from llmlens.interfaces import LLMProvider, LLMRequest, LLMResponse, ProviderError, Usage, content_text


class MockProvider:
    """Deterministic fake provider with configurable latency, text and faults.

    ``faults`` maps a model (or "*") to {error_rate, kind, retryable, latency_mult}.
    """

    def __init__(self, responder: Callable[[LLMRequest, str], str] | None = None, latency_ms: float = 0.0,
                 sleep: bool = True, seed: int = 0):
        self.responder, self.latency_ms, self.sleep = responder, latency_ms, sleep
        self.faults: dict[str, dict[str, Any]] = {}
        self.calls: list[tuple[str, LLMRequest]] = []
        self.rng = random.Random(seed)

    def _text(self, req: LLMRequest, model: str) -> str:
        if self.responder:
            return self.responder(req, model)
        h = hashlib.sha256(json.dumps([model, req.messages], sort_keys=True).encode()).hexdigest()[:8]
        if req.response_format:
            return json.dumps({"answer": h})
        return f"Mock answer {h} to: {req.last_user()[-80:]}"

    async def complete(self, req: LLMRequest, model: str) -> LLMResponse:
        self.calls.append((model, req))
        f = self.faults.get(model) or self.faults.get("*") or {}
        lat = self.latency_ms * f.get("latency_mult", 1.0)
        if self.sleep and lat:
            await asyncio.sleep(lat / 1000)
        if self.rng.random() < f.get("error_rate", 0.0):
            raise ProviderError(f.get("kind", "server_error"), "injected", retryable=f.get("retryable", True))
        text = self._text(req, model)
        return LLMResponse(text=text, model=model, provider="mock", latency_ms=lat, ttft_ms=lat / 3,
                           usage=Usage(input_tokens=count_messages(req.messages), output_tokens=count_text(text)))

    async def stream(self, req: LLMRequest, model: str) -> AsyncIterator[str | LLMResponse]:
        r = await self.complete(req, model)
        parts = r.text.split(" ")
        for i, w in enumerate(parts):
            yield w if i == len(parts) - 1 else w + " "
        yield r


class LiteLLMProvider:
    """Any hosted provider or Ollama, through the LiteLLM library."""

    @staticmethod
    def _kwargs(req: LLMRequest, model: str) -> dict[str, Any]:
        kw: dict[str, Any] = {"model": model, "messages": req.messages, "temperature": req.temperature, "num_retries": 0}
        for k in ("max_tokens", "stop", "seed", "response_format", "tools", "tool_choice"):
            if (v := getattr(req, k)) is not None:
                kw[k] = v
        return kw

    @staticmethod
    def wrap(e: Exception) -> ProviderError:
        status = int(getattr(e, "status_code", 0) or 0)
        name = type(e).__name__.lower()
        if status == 429 or "ratelimit" in name:
            return ProviderError("rate_limit", str(e)[:300])
        if "timeout" in name or status == 408:
            return ProviderError("timeout", str(e)[:300])
        if status >= 500 or "connection" in name:
            return ProviderError("server_error", str(e)[:300])
        return ProviderError("bad_request", str(e)[:300], retryable=False)

    @staticmethod
    def _usage(u: Any) -> Usage:
        if not u:
            return Usage()
        det = getattr(u, "prompt_tokens_details", None)
        return Usage(input_tokens=u.prompt_tokens or 0, output_tokens=u.completion_tokens or 0,
                     cached_tokens=(getattr(det, "cached_tokens", 0) or 0) if det else 0)

    async def complete(self, req: LLMRequest, model: str) -> LLMResponse:
        import litellm

        t0 = time.perf_counter()
        try:
            r = await litellm.acompletion(**self._kwargs(req, model))
        except Exception as e:
            raise self.wrap(e) from e
        ch = r.choices[0]
        ms = (time.perf_counter() - t0) * 1000
        tc = [t.model_dump() for t in ch.message.tool_calls] if ch.message.tool_calls else None
        return LLMResponse(text=ch.message.content or "", model=model, provider=model.split("/")[0],
                           usage=self._usage(r.usage), finish_reason=ch.finish_reason or "stop",
                           latency_ms=ms, ttft_ms=ms, tool_calls=tc)

    async def stream(self, req: LLMRequest, model: str) -> AsyncIterator[str | LLMResponse]:
        import litellm

        t0 = time.perf_counter()
        ttft, parts, usage, finish = 0.0, [], Usage(), "stop"
        try:
            s = await litellm.acompletion(**self._kwargs(req, model), stream=True,
                                          stream_options={"include_usage": True})
            async for c in s:
                if getattr(c, "usage", None):
                    usage = self._usage(c.usage)
                if not c.choices:
                    continue
                d = c.choices[0].delta.content
                finish = c.choices[0].finish_reason or finish
                if d:
                    ttft = ttft or (time.perf_counter() - t0) * 1000
                    parts.append(d)
                    yield d
        except Exception as e:
            raise self.wrap(e) from e
        text = "".join(parts)
        if not usage.input_tokens:
            usage = Usage(input_tokens=count_messages(req.messages), output_tokens=count_text(text))
        yield LLMResponse(text=text, model=model, provider=model.split("/")[0], usage=usage, finish_reason=finish,
                          latency_ms=(time.perf_counter() - t0) * 1000, ttft_ms=ttft)


class LocalOnnxProvider:
    """Small quantized models on CPU with onnxruntime (two resident models, calls serialised, greedy decoding)."""

    # model id -> (ONNX repo, file, tokenizer/config repo)
    MODELS = {
        "local/Qwen2.5-0.5B-Instruct-q4": ("onnx-community/Qwen2.5-0.5B-Instruct", "onnx/model_q4.onnx", "Qwen/Qwen2.5-0.5B-Instruct"),
        "local/SmolLM2-360M-Instruct-q4": ("HuggingFaceTB/SmolLM2-360M-Instruct", "onnx/model_q4.onnx", "HuggingFaceTB/SmolLM2-360M-Instruct"),
        "local/SmolLM2-135M-Instruct-int8": ("HuggingFaceTB/SmolLM2-135M-Instruct", "onnx/model_int8.onnx", "HuggingFaceTB/SmolLM2-135M-Instruct"),
    }

    def __init__(self, threads: int = 6) -> None:
        self.threads = threads
        self.name: str | None = None
        self.loaded: dict[str, tuple[Any, Any, tuple[int, int], set[int]]] = {}
        self.sess: Any = None
        self.tok: Any = None
        self.stop_ids: set[int] = set()
        self.kv: tuple[int, int] = (0, 0)
        self.lock = asyncio.Lock()

    def _load(self, name: str) -> None:
        if self.name == name:
            return
        if name not in self.MODELS:
            raise ProviderError("bad_request", f"unknown local model {name}", retryable=False)
        if name in self.loaded:
            self.sess, self.tok, self.kv, self.stop_ids = self.loaded[name]
            self.name = name
            return
        import onnxruntime as ort
        from huggingface_hub import hf_hub_download
        from transformers import AutoConfig, AutoTokenizer

        while len(self.loaded) > 1:
            self.loaded.pop(next(iter(self.loaded)))
        repo, file, base = self.MODELS[name]
        cfg = AutoConfig.from_pretrained(base)
        self.tok = AutoTokenizer.from_pretrained(base)
        self.kv = (cfg.num_key_value_heads, cfg.hidden_size // cfg.num_attention_heads)
        self.stop_ids = {self.tok.eos_token_id, *(i for i in self.tok.convert_tokens_to_ids(["<|im_end|>", "<|endoftext|>"]) if i is not None)}
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = self.threads
        self.sess = ort.InferenceSession(hf_hub_download(repo, file), opts, providers=["CPUExecutionProvider"])
        self.loaded[name] = (self.sess, self.tok, self.kv, self.stop_ids)
        self.name = name

    def generate(self, req: LLMRequest, model: str) -> LLMResponse:
        import numpy as np

        self._load(model)
        ids = self.tok.apply_chat_template(
            [{"role": m["role"], "content": content_text(m["content"])} for m in req.messages],
            add_generation_prompt=True, return_dict=True)["input_ids"]
        names = [i.name for i in self.sess.get_inputs()]
        pk = [n for n in names if n.startswith("past")]
        heads, dim = self.kv
        past = {n: np.zeros((1, heads, 0, dim), np.float32) for n in pk}
        limit, cur, n_total = req.max_tokens or 256, np.array([ids], np.int64), len(ids)
        out: list[int] = []
        lps: list[float] = []
        finish, ttft, t0 = "length", 0.0, time.perf_counter()
        while len(out) < limit:
            feed = {"input_ids": cur, "attention_mask": np.ones((1, n_total), np.int64), **past}
            if "position_ids" in names:
                feed["position_ids"] = np.arange(n_total - cur.shape[1], n_total, dtype=np.int64)[None]
            res = self.sess.run(None, feed)
            logits = res[0][0, -1].astype(np.float64)
            t = int(logits.argmax())  # temperature is ignored: local decoding is always greedy
            ttft = ttft or (time.perf_counter() - t0) * 1000
            lps.append(float(-np.log(np.exp(logits - logits[t]).sum())))
            past = {n: res[i + 1] for i, n in enumerate(pk)}
            if t in self.stop_ids:
                finish = "stop"
                break
            out.append(t)
            cur, n_total = np.array([[t]], np.int64), n_total + 1
        ms = (time.perf_counter() - t0) * 1000
        text = self.tok.decode(out, skip_special_tokens=True).strip()
        for s in req.stop or []:
            text = text.split(s)[0]
        return LLMResponse(text=text, model=model, provider="local", usage=Usage(input_tokens=len(ids), output_tokens=len(out)),
                           finish_reason=finish, latency_ms=ms, ttft_ms=ttft, avg_logprob=sum(lps) / len(lps) if lps else None)

    async def complete(self, req: LLMRequest, model: str) -> LLMResponse:
        async with self.lock:
            return await asyncio.to_thread(self.generate, req, model)

    async def stream(self, req: LLMRequest, model: str) -> AsyncIterator[str | LLMResponse]:
        r = await self.complete(req, model)  # no incremental output for local models
        yield r.text
        yield r


class MultiProvider:
    """Dispatch on the model prefix: mock/*, local/*, everything else to LiteLLM."""

    def __init__(self, mock: LLMProvider | None = None):
        self.mock: LLMProvider = mock or MockProvider()
        self.local: LLMProvider = LocalOnnxProvider()
        self.lite: LLMProvider = LiteLLMProvider()

    def _pick(self, model: str) -> LLMProvider:
        return self.mock if model.startswith("mock/") else self.local if model.startswith("local/") else self.lite

    async def complete(self, req: LLMRequest, model: str) -> LLMResponse:
        return await self._pick(model).complete(req, model)

    async def stream(self, req: LLMRequest, model: str) -> AsyncIterator[str | LLMResponse]:
        async for c in self._pick(model).stream(req, model):
            yield c


class CircuitBreaker:
    """Opens after ``threshold`` consecutive failures; lets one probe through every ``reset_s``."""

    def __init__(self, threshold: int = 5, reset_s: float = 30.0, clock: Callable[[], float] = time.monotonic):
        self.threshold, self.reset_s, self.clock = threshold, reset_s, clock
        self.fails: dict[str, int] = {}
        self.opened: dict[str, float] = {}

    def allow(self, key: str) -> bool:
        t = self.opened.get(key)
        if t is None:
            return True
        if self.clock() - t >= self.reset_s:
            self.opened[key] = self.clock()
            return True
        return False

    def record(self, key: str, ok: bool) -> None:
        if ok:
            self.fails.pop(key, None)
            self.opened.pop(key, None)
            return
        self.fails[key] = self.fails.get(key, 0) + 1
        if self.fails[key] >= self.threshold:
            self.opened[key] = self.clock()


class ResilientProvider:
    """Timeouts, jittered retries on retryable errors, circuit breaker, fallback chain."""

    def __init__(self, inner: LLMProvider, fallbacks: dict[str, list[str]] | None = None, retries: int = 2,
                 backoff_s: float = 0.2, timeout_s: float = 60.0, breaker: CircuitBreaker | None = None):
        self.inner, self.fallbacks, self.retries = inner, fallbacks or {}, retries
        self.backoff_s, self.timeout_s = backoff_s, timeout_s
        self.breaker = breaker or CircuitBreaker()

    def chain(self, model: str, allowed: list[str] | None = None) -> list[str]:
        ok = [m for m in self.fallbacks.get(model, []) if not allowed or "*" in allowed or m in allowed]
        return [model, *ok]

    async def complete(self, req: LLMRequest, model: str, allowed: list[str] | None = None) -> LLMResponse:
        last = ProviderError("circuit_open", "all providers unavailable")
        for m in self.chain(model, allowed):
            if not self.breaker.allow(m):
                continue
            for attempt in range(self.retries + 1):
                try:
                    r = await asyncio.wait_for(self.inner.complete(req, m), self.timeout_s)
                    self.breaker.record(m, True)
                    return r
                except TimeoutError:
                    last = ProviderError("timeout", f"{m} exceeded {self.timeout_s}s")
                except ProviderError as e:
                    last = e
                if not last.retryable:
                    raise last  # the request itself is bad: another provider will not help
                self.breaker.record(m, False)
                if attempt < self.retries and m not in self.breaker.opened:
                    await asyncio.sleep(self.backoff_s * 2**attempt * (0.5 + random.random()))
                else:
                    break
        raise last

    async def stream(self, req: LLMRequest, model: str,
                     allowed: list[str] | None = None) -> AsyncIterator[str | LLMResponse]:
        """Falls back only before the first token; afterwards an error must surface."""
        last = ProviderError("circuit_open", "all providers unavailable")
        for m in self.chain(model, allowed):
            if not self.breaker.allow(m):
                continue
            started = False
            it = aiter(self.inner.stream(req, m))
            try:
                while True:
                    try:
                        c = await asyncio.wait_for(anext(it), self.timeout_s)
                    except StopAsyncIteration:
                        break
                    started = True
                    yield c
                self.breaker.record(m, True)
                return
            except (ProviderError, TimeoutError) as e:
                last = e if isinstance(e, ProviderError) else ProviderError("timeout", f"{m} timed out")
                if last.retryable:
                    self.breaker.record(m, False)
                if started or not last.retryable:
                    raise last from e
        raise last
