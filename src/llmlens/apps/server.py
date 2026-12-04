"""HTTP server for the three sample apps (one process; the paths separate them)."""
from __future__ import annotations

from typing import Any

from fastapi import FastAPI
from pydantic import BaseModel, Field

from llmlens.apps.docsqa.core import Retriever, answer
from llmlens.apps.summarizer.core import summarize
from llmlens.apps.tickettriage.core import triage
from llmlens.config import load_yaml
from llmlens.sdk import GatewayClient, init_tracing


class Text(BaseModel):
    text: str = Field(max_length=50_000)
    prompt_version: str | None = None


def create_app(clients: dict[str, GatewayClient] | None = None, retriever: Retriever | None = None) -> FastAPI:
    keys = load_yaml("apps.yaml")["apps"]
    cl = clients or {a: GatewayClient(keys[a]["key"]) for a in ("docsqa", "tickettriage", "summarizer")}
    r = retriever or Retriever.from_file()
    app = FastAPI(title="LLMLens sample apps")

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.post("/docsqa/answer")
    async def qa(b: Text) -> dict[str, Any]:
        return await answer(b.text, cl["docsqa"], r, b.prompt_version)

    @app.post("/tickettriage/triage")
    async def tt(b: Text) -> dict[str, Any]:
        return await triage(b.text, cl["tickettriage"], b.prompt_version)

    @app.post("/summarizer/summarize")
    async def sm(b: Text) -> dict[str, Any]:
        return await summarize(b.text, cl["summarizer"], b.prompt_version)

    return app


def main() -> FastAPI:
    init_tracing("apps")
    return create_app()
