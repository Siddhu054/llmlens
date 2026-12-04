import httpx
import pytest

from llmlens.api.app import create_app
from llmlens.apps.docsqa.core import Retriever, answer
from llmlens.apps.summarizer.core import summarize
from llmlens.apps.tickettriage.core import triage
from llmlens.embeddings import HashEmbedder
from llmlens.ingest.models import LLMCall, Rollup, Span, Trace
from llmlens.ingest.rollups import aggregate, build_rollups, fetch_calls
from llmlens.online.sampler import Sampler, SamplerConfig
from llmlens.online.workers import OnlineWorker
from llmlens.sdk import GatewayClient

DOCS = [{"id": f"d{i}", "text": t} for i, t in enumerate(["Cats sleep a lot.", "Dogs bark.", "Fish swim.", "Paris is in France."])]


@pytest.fixture
def api(store):
    return httpx.AsyncClient(transport=httpx.ASGITransport(create_app(store)), base_url="http://api")


def client(http, app):
    return GatewayClient(f"dev-{app}", "http://gw/v1", http)


async def test_three_apps_full_traces(http, store, api, mock):
    r = Retriever(DOCS, HashEmbedder())
    out = await answer("Where is Paris?", client(http, "docsqa"), r)
    assert "d3" in out["chunk_ids"]
    mock.responder = lambda q, m: '{"category":"billing","priority":"low","order_id":null,"product":null}'
    assert (await triage("bill?", client(http, "tickettriage")))["fields"]["category"] == "billing"
    await summarize("A: hi\nB: bye", client(http, "summarizer"))
    with store.session() as db:
        assert db.query(Trace).count() == 3
        qa = db.query(Trace).filter_by(app_id="docsqa").one()
        spans = {s.name: s for s in db.query(Span).filter_by(trace_id=qa.trace_id)}
        assert set(spans) == {"app.request", "retrieval", "rerank", "llm.generate", "postprocess"}
        root = spans["app.request"]
        assert all(s.parent_id == root.span_id for n, s in spans.items() if n != "app.request")
        call = db.query(LLMCall).filter_by(trace_id=qa.trace_id).one()
        assert call.in_tokens and call.out_tokens and call.cost_usd > 0 and call.prompt_version == "v1" and call.latency_ms > 0
    d = (await api.get(f"/traces/{qa.trace_id}")).json()
    assert len(d["spans"]) == 5 and d["duration_ms"] > 0


async def test_dashboard_metrics_match_sql(http, store, api, mock):
    for i in range(12):
        await client(http, "docsqa").chat([{"role": "user", "content": f"question {i % 8}"}])
    from sqlalchemy import func, select

    with store.session() as db:
        n, cost, toks = db.execute(select(func.count(), func.sum(LLMCall.cost_usd), func.sum(LLMCall.in_tokens + LLMCall.out_tokens)).where(LLMCall.app_id == "docsqa")).one()
    m = (await api.get("/apps/docsqa/metrics?group_by=cache_status")).json()
    assert m["total"]["requests"] == n == 12 and m["total"]["cost_usd"] == pytest.approx(cost) and m["total"]["tokens"] == toks
    assert m["groups"]["exact"]["requests"] + m["groups"].get("semantic", {"requests": 0})["requests"] + m["groups"]["miss"]["requests"] == 12
    c = (await api.get("/cost/summary")).json()
    assert c["total"] == pytest.approx(cost) and c["saved_by_cache"] > 0
    calls = fetch_calls(store, 0, 1e12)
    lo, hi = calls[0].ts, calls[-1].ts + 1
    build_rollups(store, lo, hi)
    build_rollups(store, lo, hi)
    with store.session() as db:
        assert sum(r.requests for r in db.query(Rollup)) == 12 == aggregate(calls)["requests"]


async def test_ingest_idempotent_validation_feedback_delete(api, store):
    sp = {"trace_id": "a" * 32, "span_id": "b" * 16, "name": "x", "start": 1.0, "end": 2.0, "app_id": "z", "attrs": {"llmlens.prompt": "me@x.com"}}
    assert (await api.post("/ingest/spans", json={"spans": [sp]})).json() == {"accepted": 1}
    assert (await api.post("/ingest/spans", json={"spans": [sp]})).json() == {"accepted": 0}
    assert (await api.post("/ingest/spans", json={"spans": [{**sp, "trace_id": "x"}]})).status_code == 422
    assert (await api.post("/ingest/feedback", json={"trace_id": "a" * 32, "value": -1})).status_code == 200
    assert (await api.post("/ingest/feedback", json={"trace_id": "nope", "value": 1})).status_code == 404
    assert (await api.delete("/traces/" + "a" * 32)).json() == {"deleted": 1}
    assert (await api.get("/traces/" + "a" * 32)).status_code == 404
    assert store.apply_retention(1e12) == 0


async def test_online_worker(http, store, mock, api):
    mock.responder = lambda q, m: "not json"
    await triage("bill?", client(http, "tickettriage"))
    w = OnlineWorker(store, Sampler(SamplerConfig(rate=1.0)), settle_s=-10)
    assert await w.run_once() == 1 and await w.run_once() == 0
    s = {x["evaluator"]: x["score"] for x in (await api.get("/online/scores")).json()}
    assert s["schema"] == 0.0 and s["quality"] == pytest.approx(0.75)


async def test_prompt_api(api):
    for v in ("v1", "v2"):
        assert (await api.post("/prompts", json={"name": "p", "version": v, "template": "t " + v})).status_code == 200
    assert (await api.post("/prompts", json={"name": "p", "version": "v1", "template": "z"})).status_code == 409
    assert (await api.post("/prompts/p/promote", json={"version": "v2"})).status_code == 409
    assert "+t v2" in (await api.get("/prompts/p/diff?a=v1&b=v2")).json()["diff"]
    assert (await api.post("/prompts/p/rollout", json={"mode": "bad", "base": "v1", "candidate": "v2"})).status_code == 400
    assert (await api.post("/prompts/p/rollout", json={"mode": "ab", "base": "v1", "candidate": "v2"})).status_code == 200


async def test_misc_endpoints(api):
    for p in ("/health", "/apps", "/alerts", "/alerts/rules", "/failures/clusters", "/cost/forecast", "/budgets", "/evals/runs", "/compare/latest-benchmark"):
        assert (await api.get(p)).status_code == 200, p
    assert (await api.post("/alerts/99/ack")).status_code == 404


def test_git_prompts_sync(store):
    from llmlens.prompts.registry import PromptRegistry
    from llmlens.prompts.sync import load_prompt, sync

    reg = PromptRegistry(store)
    assert "docsqa@v1" in sync(reg) and sync(reg)
    assert reg.get("docsqa").version == "v1" and load_prompt("docsqa")[0] == "v1"
    assert not reg.get("docsqa").template.startswith("---")
