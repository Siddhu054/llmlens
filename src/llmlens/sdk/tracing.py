"""OpenTelemetry setup, exporter, decorators and context helpers used by LLM apps."""
from __future__ import annotations

import functools
import inspect
import json
import logging
import os
import threading
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import httpx
from opentelemetry import propagate, trace
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import ReadableSpan, TracerProvider
from opentelemetry.sdk.trace.export import (
    BatchSpanProcessor,
    SimpleSpanProcessor,
    SpanExporter,
    SpanExportResult,
)

from llmlens.config import get_settings

log = logging.getLogger("llmlens.sdk")


def span_to_dict(s: ReadableSpan) -> dict[str, Any]:
    c = s.get_span_context()
    assert c is not None
    attrs = {k: list(v) if isinstance(v, tuple) else v for k, v in (s.attributes or {}).items()}
    return {
        "trace_id": format(c.trace_id, "032x"), "span_id": format(c.span_id, "016x"),
        "parent_id": format(s.parent.span_id, "016x") if s.parent else None,
        "name": s.name, "kind": attrs.get("llmlens.kind", "span"),
        "start": (s.start_time or 0) / 1e9, "end": (s.end_time or 0) / 1e9,
        "status": "error" if s.status.status_code == trace.StatusCode.ERROR else "ok",
        "app_id": attrs.get("llmlens.app") or s.resource.attributes.get("service.name"), "attrs": attrs,
    }


class PlatformExporter(SpanExporter):
    """POST spans to the ingest API from the batch thread; buffer to disk when it is down."""

    def __init__(self, url: str, buffer_path: str, api_key: str = "", max_buffer_bytes: int = 50_000_000):
        self.url, self.buf, self.max_buf = url.rstrip("/") + "/ingest/spans", Path(buffer_path), max_buffer_bytes
        self.client = httpx.Client(timeout=5.0, headers={"x-api-key": api_key} if api_key else {})
        self.lock = threading.Lock()

    def export(self, spans: Sequence[ReadableSpan]) -> SpanExportResult:
        batch = [span_to_dict(s) for s in spans]
        with self.lock:
            try:
                self._flush_buffer()
                self.client.post(self.url, json={"spans": batch}).raise_for_status()
            except httpx.HTTPError as e:
                log.warning("trace store unavailable (%s): buffering %d spans", type(e).__name__, len(batch))
                self._buffer(batch)
        return SpanExportResult.SUCCESS

    def _buffer(self, batch: list[dict[str, Any]]) -> None:
        from llmlens.redact import scrub

        if self.buf.exists() and self.buf.stat().st_size > self.max_buf:
            log.error("span buffer full, dropping %d spans", len(batch))
            return
        mode = get_settings().store_prompts
        with open(self.buf, "a", encoding="utf-8") as f:  # raw PII must not reach disk here either
            f.writelines(json.dumps(scrub(s, mode)) + "\n" for s in batch)

    def _flush_buffer(self) -> None:
        if not self.buf.exists():
            return
        rows = [json.loads(ln) for ln in self.buf.read_text(encoding="utf-8").splitlines()]
        for i in range(0, len(rows), 500):
            self.client.post(self.url, json={"spans": rows[i:i + 500]}).raise_for_status()
        self.buf.unlink()


class CallbackExporter(SpanExporter):
    """Hand span dicts to a function (tests, benchmarks, in-process store)."""

    def __init__(self, fn: Callable[[list[dict[str, Any]]], Any]):
        self.fn = fn

    def export(self, spans: Sequence[ReadableSpan]) -> SpanExportResult:
        self.fn([span_to_dict(s) for s in spans])
        return SpanExportResult.SUCCESS


# A private provider rather than the global one: frameworks (e.g. FastAPI) emit their own spans to the
# global provider, and those would pollute app traces.
_provider: TracerProvider | None = None


def get_tracer(name: str) -> trace.Tracer:
    return _provider.get_tracer(name) if _provider else trace.NoOpTracer()


def init_tracing(service: str, exporter: SpanExporter | None = None, sync: bool = False) -> TracerProvider:
    """Create the LLMLens tracer provider (first call) and attach an exporter."""
    global _provider
    s = get_settings()
    if _provider is None:
        _provider = TracerProvider(resource=Resource.create({"service.name": service}))
    tp = _provider
    exporter = exporter or PlatformExporter(s.platform_url, f"{service}-{s.span_buffer_path}", s.admin_api_key)
    tp.add_span_processor(SimpleSpanProcessor(exporter) if sync else BatchSpanProcessor(exporter, schedule_delay_millis=1000))
    if os.environ.get("LLMLENS_INSTRUMENT_OPENAI"):
        from llmlens.sdk.client import instrument_openai

        instrument_openai()
    return tp


@contextmanager
def span(name: str, kind: str = "span", app: str | None = None, **attrs: Any) -> Iterator[trace.Span]:
    """``with span("retrieval", kind="retrieval", k=3) as s: ...`` (attributes get an llmlens. prefix)."""
    with get_tracer("llmlens.sdk").start_as_current_span(name) as s:
        s.set_attribute("llmlens.kind", kind)
        if app:
            s.set_attribute("llmlens.app", app)
        for k, v in attrs.items():
            s.set_attribute("llmlens." + k, v)
        yield s


def traced(name: str | None = None, kind: str = "span", app: str | None = None) -> Callable[[Any], Any]:
    """Decorator for sync and async functions."""

    def deco(fn: Any) -> Any:
        label = name or fn.__name__
        if inspect.iscoroutinefunction(fn):
            @functools.wraps(fn)
            async def aw(*a: Any, **k: Any) -> Any:
                with span(label, kind, app):
                    return await fn(*a, **k)
            return aw

        @functools.wraps(fn)
        def w(*a: Any, **k: Any) -> Any:
            with span(label, kind, app):
                return fn(*a, **k)
        return w

    return deco


def trace_headers() -> dict[str, str]:
    """W3C trace headers for the current span."""
    h: dict[str, str] = {}
    propagate.inject(h)
    return h
