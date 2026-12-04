import httpx
import openai
import pytest

from llmlens.gateway.auth import AppPolicy
from llmlens.gateway.pricing import PriceBook
from llmlens.interfaces import Usage

H = {"authorization": "Bearer dev-docsqa"}


def body(text="what is a list?", **kw):
    return {"model": "auto", "messages": [{"role": "user", "content": text}], "temperature": 0, **kw}


async def post(http, b, **h):
    return await http.post("/v1/chat/completions", json=b, headers={**H, **h})


async def test_auth_and_validation(http):
    assert (await http.post("/v1/chat/completions", json=body())).status_code == 401
    assert (await post(http, {"messages": []})).status_code == 400
    assert (await post(http, body("x" * 1_100_000))).status_code == 413
    assert (await http.get("/v1/models", headers=H)).json()["data"][0]["id"] == "auto"


async def test_cache_flow_headers_and_cost(http, gateway, store):
    r1 = await post(http, body())
    assert r1.headers["x-llmlens-cache"] == "miss"
    u = r1.json()["usage"]
    want = PriceBook().cost(r1.headers["x-llmlens-model"], Usage(input_tokens=u["prompt_tokens"], output_tokens=u["completion_tokens"]))
    assert float(r1.headers["x-llmlens-cost-usd"]) == pytest.approx(want, abs=1e-8) and want > 0
    r2 = await post(http, body())
    assert r2.headers["x-llmlens-cache"] == "exact" and float(r2.headers["x-llmlens-cost-usd"]) == 0
    assert r2.json()["choices"][0]["message"]["content"] == r1.json()["choices"][0]["message"]["content"]
    r3 = await post(http, body("What is a list"))  # hash embedder ignores case and punctuation
    assert r3.headers["x-llmlens-cache"] == "semantic"
    n = len(gateway.state.mock.calls)
    for b, h in ((body(), {"x-llmlens-no-cache": "1"}), (body(temperature=1), {}), (body("what happened today?"), {}),
                 (body("show my account balance"), {}), (body(), {"x-llmlens-prompt-version": "v9"})):
        assert (await post(http, b, **h)).headers["x-llmlens-cache"] == "miss"
        n += 1
        assert len(gateway.state.mock.calls) == n
    # personalised answers were not stored either
    assert (await post(http, body("show my account balance"))).headers["x-llmlens-cache"] == "miss"


async def test_no_cross_app_hits(http):
    await post(http, body("shared?"))
    r = await http.post("/v1/chat/completions", json=body("shared?"), headers={"authorization": "Bearer dev-summarizer"})
    assert r.headers["x-llmlens-cache"] == "miss"


async def test_pii_response_not_cached(http, mock):
    mock.responder = lambda r, m: "email bob@example.com"
    await post(http, body("who owns it"))
    assert (await post(http, body("who owns it"))).headers["x-llmlens-cache"] == "miss"


async def test_fallback_and_error_mapping(http, mock, store):
    mock.faults["mock/strong"] = {"error_rate": 1.0}
    r = await post(http, body(model="mock/strong"))
    assert r.status_code == 200 and r.headers["x-llmlens-model"] == "mock/cheap" and "fallback" in r.headers["x-llmlens-route-reason"]
    mock.faults["*"] = {"error_rate": 1.0, "kind": "rate_limit"}
    mock.faults.pop("mock/strong")
    r = await post(http, body("other", model="mock/judge"))
    assert r.status_code == 429
    with store.session() as db:
        from llmlens.ingest.models import LLMCall

        assert db.query(LLMCall).filter(LLMCall.error_type == "rate_limit").count() == 1


async def test_redis_down_degrades(http, gateway):
    async def boom(*a, **k):
        raise ConnectionError

    pl = gateway.state.pipeline
    for obj, name in ((pl.exact.kv, "get"), (pl.exact.kv, "set"), (pl.exact.kv, "take"), (pl.exact.kv, "incrby"), (pl.semantic.index, "search"), (pl.semantic.index, "add")):
        setattr(obj, name, boom)
    r = await post(http, body())
    assert r.status_code == 200 and r.headers["x-llmlens-cache"] == "miss"


async def test_budgets_rate_limit_allowlist(http, gateway, mock):
    apps = gateway.state.registry.apps
    apps["docsqa"] = AppPolicy(**{**apps["docsqa"].model_dump(), "rpm": 12})
    codes = [(await post(http, body(f"q {i}"))).status_code for i in range(4)]
    assert codes.count(429) == 2
    apps["docsqa"].rpm = 1e6
    gateway.state.pipeline.budgets.kv.buckets.clear()
    await gateway.state.pipeline.budgets.add("docsqa", 999)
    r = await post(http, body("long " * 400))
    assert r.headers["x-llmlens-route-reason"].startswith("budget:downgrade") and r.headers["x-llmlens-model"] == "mock/cheap"
    apps["docsqa"].on_hard_limit = "block"
    assert (await post(http, body("blocked"))).status_code == 402
    apps["summarizer"].models = ["mock/cheap"]
    S = {"authorization": "Bearer dev-summarizer"}
    r = await http.post("/v1/chat/completions", json=body(model="mock/strong"), headers=S)
    assert r.status_code == 403
    mock.faults["mock/cheap"] = {"error_rate": 1.0}
    r = await http.post("/v1/chat/completions", json=body("fb"), headers=S)
    assert r.status_code == 502, "fallback must respect the app's allow-list"


async def test_cascade(gateway, http, mock):
    from llmlens.gateway.router.cascade import CascadeRouter

    gateway.state.pipeline.router = CascadeRouter("mock/strong", "mock/cheap", {"uncertain_phrases": ["i don't know"]})
    mock.responder = lambda r, m: "I don't know" if m == "mock/cheap" else "42"
    r = await post(http, body("the answer"))
    assert r.json()["choices"][0]["message"]["content"] == "42" and "escalated" in r.headers["x-llmlens-route-reason"]
    pb = PriceBook()
    strong_only = pb.cost("mock/strong", Usage(input_tokens=r.json()["usage"]["prompt_tokens"], output_tokens=r.json()["usage"]["completion_tokens"]))
    assert float(r.headers["x-llmlens-cost-usd"]) > strong_only, "the wasted cheap call is charged"


async def test_official_openai_client(gateway):
    http = httpx.AsyncClient(transport=httpx.ASGITransport(gateway))
    c = openai.AsyncOpenAI(api_key="dev-docsqa", base_url="http://gw/v1", http_client=http)
    r = await c.chat.completions.create(model="auto", messages=[{"role": "user", "content": "hello"}])
    assert r.choices[0].message.content.startswith("Mock answer") and r.usage.total_tokens > 0
    text, usage = "", None
    s = await c.chat.completions.create(model="auto", messages=[{"role": "user", "content": "stream me"}], stream=True, stream_options={"include_usage": True})
    async for ch in s:
        usage = ch.usage or usage
        if ch.choices:
            text += ch.choices[0].delta.content or ""
    assert text.startswith("Mock answer") and not text.endswith(" ") and usage.total_tokens > 0
    assert [m.id for m in (await c.models.list()).data][0] == "auto"
    with pytest.raises(openai.AuthenticationError):
        await openai.AsyncOpenAI(api_key="bad", base_url="http://gw/v1", http_client=http).chat.completions.create(model="auto", messages=[{"role": "user", "content": "x"}])


async def test_stream_error_before_first_token_is_http_error(http, mock):
    mock.faults["*"] = {"error_rate": 1.0}
    assert (await post(http, body(stream=True))).status_code == 502


async def test_prompt_injection_of_pii_not_stored(http, store):
    await post(http, body("I am bob@example.com, hi"))
    from llmlens.ingest.models import Span

    with store.session() as db:
        blob = str([s.attrs for s in db.query(Span)])
    assert "bob@example.com" not in blob and "[EMAIL]" in blob
