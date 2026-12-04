"""Shared data types and the pluggable-part interfaces."""
from __future__ import annotations

from collections.abc import AsyncIterator
from typing import Any, Protocol, runtime_checkable

from pydantic import BaseModel, Field


class RequestMeta(BaseModel):
    """Gateway metadata that accompanies a request (from the app key and x-llmlens-* headers)."""

    app_id: str = "default"
    user_id: str | None = None
    prompt_id: str | None = None
    prompt_version: str | None = None
    session_id: str | None = None
    tags: list[str] = Field(default_factory=list)
    no_cache: bool = False
    context_hash: str = ""
    kb_version: str = ""
    traceparent: str | None = None


class LLMRequest(BaseModel):
    model: str = "auto"
    messages: list[dict[str, Any]]
    temperature: float = 0.0
    max_tokens: int | None = None
    stop: list[str] | None = None
    seed: int | None = None
    response_format: dict[str, Any] | None = None
    tools: list[dict[str, Any]] | None = None
    tool_choice: Any | None = None
    meta: RequestMeta = Field(default_factory=RequestMeta)

    def last_user(self) -> str:
        for m in reversed(self.messages):
            if m.get("role") == "user":
                return content_text(m.get("content"))
        return ""


def content_text(content: Any) -> str:
    """Flatten OpenAI string-or-parts message content to text."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(p.get("text", "") for p in content if isinstance(p, dict))
    return ""


class Usage(BaseModel):
    input_tokens: int = 0
    output_tokens: int = 0
    cached_tokens: int = 0


class LLMResponse(BaseModel):
    text: str
    model: str
    provider: str = "mock"
    usage: Usage = Field(default_factory=Usage)
    finish_reason: str = "stop"
    latency_ms: float = 0.0
    ttft_ms: float = 0.0
    tool_calls: list[dict[str, Any]] | None = None
    avg_logprob: float | None = None


class ProviderError(Exception):
    def __init__(self, kind: str, message: str = "", retryable: bool = True):
        super().__init__(message or kind)
        self.kind = kind
        self.retryable = retryable


class RouteDecision(BaseModel):
    model: str
    reason: str
    p_cheap_ok: float | None = None
    cascade: bool = False


class EvalScore(BaseModel):
    name: str
    score: float | None
    rationale: str = ""
    judged_by: str = "deterministic"
    meta: dict[str, Any] = Field(default_factory=dict)


@runtime_checkable
class LLMProvider(Protocol):
    async def complete(self, req: LLMRequest, model: str) -> LLMResponse: ...
    def stream(self, req: LLMRequest, model: str) -> AsyncIterator[str | LLMResponse]:
        """Yield text deltas, then exactly one final LLMResponse."""
        ...


class Cache(Protocol):
    async def get(self, req: LLMRequest, model: str) -> LLMResponse | None: ...
    async def put(self, req: LLMRequest, model: str, resp: LLMResponse, trace_id: str) -> None: ...


class Router(Protocol):
    def route(self, req: LLMRequest, allowed: list[str]) -> RouteDecision: ...


class Evaluator(Protocol):
    name: str

    async def evaluate(self, example: dict[str, Any], output: dict[str, Any]) -> EvalScore: ...


class TraceStore(Protocol):
    def write_spans(self, spans: list[dict[str, Any]]) -> int: ...


class Notifier(Protocol):
    def notify(self, alert: dict[str, Any]) -> None: ...


class Embedder(Protocol):
    def encode(self, texts: list[str]) -> Any:
        """Return an L2-normalised float32 array of shape (n, d)."""
        ...
