"""Summarizer: short summaries of conversations or articles."""
from __future__ import annotations

from typing import Any

from llmlens.interfaces import LLMRequest, RequestMeta
from llmlens.prompts.sync import load_prompt
from llmlens.sdk.client import GatewayClient
from llmlens.sdk.tracing import span

APP = "summarizer"


def build_messages(text: str, template: str) -> list[dict[str, Any]]:
    return [{"role": "system", "content": template}, {"role": "user", "content": "Conversation:\n" + text.strip()}]


def build_request(text: str, version: str | None = None) -> LLMRequest:
    v, tpl = load_prompt(APP, version)
    return LLMRequest(messages=build_messages(text, tpl), max_tokens=96,
                      meta=RequestMeta(app_id=APP, prompt_id=APP, prompt_version=v))


async def summarize(text: str, client: GatewayClient, version: str | None = None, **kw: Any) -> dict[str, Any]:
    v, tpl = load_prompt(APP, version)
    with span("app.request", kind="app", app=APP):
        res = await client.chat(build_messages(text, tpl), prompt_id=APP, prompt_version=v, max_tokens=96, **kw)
        with span("postprocess", kind="postprocess", app=APP):
            out = res.text.strip()
    return {"answer": out, "gateway": res.model_dump()}
