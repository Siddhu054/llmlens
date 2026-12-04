"""TicketTriage: classify and extract fields from support tickets into JSON."""
from __future__ import annotations

import json
from typing import Any

from llmlens.gateway.router.cascade import strip_fence
from llmlens.interfaces import LLMRequest, RequestMeta
from llmlens.prompts.sync import load_prompt
from llmlens.sdk.client import GatewayClient
from llmlens.sdk.tracing import span

APP = "tickettriage"
CATEGORIES = ["billing", "shipping", "technical", "account", "refund"]
SCHEMA: dict[str, Any] = {
    "type": "object", "required": ["category", "priority", "order_id", "product"],
    "properties": {"category": {"enum": CATEGORIES}, "priority": {"enum": ["low", "medium", "high"]},
                   "order_id": {"type": ["string", "null"]}, "product": {"type": ["string", "null"]}}}
RESPONSE_FORMAT = {"type": "json_schema", "json_schema": {"name": "triage", "schema": SCHEMA}}


def build_messages(ticket: str, template: str) -> list[dict[str, Any]]:
    return [{"role": "system", "content": template}, {"role": "user", "content": f"Ticket: {ticket}"}]


def build_request(ticket: str, version: str | None = None) -> LLMRequest:
    v, tpl = load_prompt(APP, version)
    return LLMRequest(messages=build_messages(ticket, tpl), max_tokens=96, response_format=RESPONSE_FORMAT,
                      meta=RequestMeta(app_id=APP, prompt_id=APP, prompt_version=v))


def parse(text: str) -> dict[str, Any] | None:
    try:
        obj = json.loads(strip_fence(text))
        return obj if isinstance(obj, dict) else None
    except json.JSONDecodeError:
        return None


async def triage(ticket: str, client: GatewayClient, version: str | None = None, **kw: Any) -> dict[str, Any]:
    v, tpl = load_prompt(APP, version)
    with span("app.request", kind="app", app=APP, query=ticket):
        res = await client.chat(build_messages(ticket, tpl), prompt_id=APP, prompt_version=v, max_tokens=96,
                                response_format=RESPONSE_FORMAT, **kw)
        with span("postprocess", kind="postprocess", app=APP) as s:
            fields = parse(res.text)
            s.set_attribute("llmlens.schema_ok", fields is not None)
    return {"answer": res.text, "fields": fields, "gateway": res.model_dump()}
