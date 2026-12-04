"""Unit tests: pricing, tokens, caches, policy, routing, providers, redaction."""
import json

import numpy as np
import pytest

from llmlens.embeddings import HashEmbedder
from llmlens.gateway.auth import AppPolicy, AppRegistry
from llmlens.gateway.budgets import BudgetManager, forecast_month_end
from llmlens.gateway.cache.exact import exact_key
from llmlens.gateway.cache.policy import CachePolicy
from llmlens.gateway.cache.semantic import SemanticCache, context_key
from llmlens.gateway.kv import MemoryKV, MemoryVectorIndex, RedisKV
from llmlens.gateway.pricing import PriceBook
from llmlens.gateway.providers import CircuitBreaker, LiteLLMProvider, MockProvider, ResilientProvider
from llmlens.gateway.router.cascade import CascadeRouter
from llmlens.gateway.router.features import FEATURE_NAMES, handcrafted
from llmlens.gateway.router.learned import LearnedRouter
from llmlens.gateway.router.rules import RulesRouter
from llmlens.gateway.tokens import OptimizeConfig, compact, count_text, optimize, trim_context
from llmlens.interfaces import LLMRequest, LLMResponse, ProviderError, RequestMeta, Usage
from llmlens.redact import for_storage, has_pii, redact, scrub


def req(text="hello", app="a", **kw):
    meta = kw.pop("meta", {})
    return LLMRequest(messages=[{"role": "user", "content": text}], meta=RequestMeta(app_id=app, **meta), **kw)


# ---- pricing ----
def test_cost_with_cached_tokens_and_history():
    from datetime import UTC, datetime

    pb = PriceBook({"models": {"m": [
        {"effective_from": "2024-01-01", "input": 10, "output": 20, "cached_input": 1},
        {"effective_from": "2025-01-01", "input": 2, "output": 4, "cached_input": 1}]}})
    u = Usage(input_tokens=1_000_000, output_tokens=500_000, cached_tokens=400_000)
    assert pb.cost("m", u, datetime(2024, 6, 1, tzinfo=UTC)) == pytest.approx(0.6 * 10 + 0.4 * 1 + 0.5 * 20)
    assert pb.cost("m", u, datetime(2025, 6, 1, tzinfo=UTC)) == pytest.approx(0.6 * 2 + 0.4 + 0.5 * 4)
    assert pb.cost("m", u, datetime(2023, 1, 1, tzinfo=UTC)) is None
    assert pb.cost("unknown", u) is None


# ---- tokens ----
def test_token_count_and_compact():
    assert count_text("") == 0
    assert count_text("hello world") == 2
    assert compact("Please do   X.\nPlease do X.\n\n") == "do X."


def test_trim_context_dedupes_ranks_and_keeps_question():
    t = "Passages:\n[1] cats sleep\n[2] dogs bark loudly\n[3] dogs bark loudly\n[4] fish swim\n\nQuestion: do dogs bark?"
    out = trim_context(t, "do dogs bark?", 1)
    assert out == "Passages:\n[1] dogs bark loudly\n\nQuestion: do dogs bark?"
    assert trim_context("no chunks", "q", 1) == "no chunks"


def test_optimize_is_a_copy_and_reports_techniques():
    r = req("hi", max_tokens=500)
    o, applied = optimize(r, OptimizeConfig(output_control=True, max_output_tokens=10))
    assert o.max_tokens == 10 and r.max_tokens == 500 and applied == ["output_control"]


# ---- cache ----
def test_exact_key_isolation():
    k = exact_key(req("x"), "m")
    assert k == exact_key(req(" x "), "m")
    for other in (req("x", app="b"), req("x", temperature=0.1), req("x", meta={"prompt_version": "v2"}),
                  req("x", meta={"kb_version": "2"}), req("y")):
        assert exact_key(other, "m") != k
    assert exact_key(req("x"), "m2") != k


@pytest.mark.parametrize("r,ok", [
    (req("what is a list"), True), (req("what is the weather today"), False), (req("where is my order"), False),
    (req("mail bob@example.com"), False), (req("x", temperature=0.9), False),
    (req("x", tools=[{"type": "function"}]), False), (req("x", meta={"no_cache": True}), False),
    (req("[1] today it rained\n\nQuestion: what fell?"), True)])
def test_cache_policy_request(r, ok):
    assert CachePolicy().request_ok(r)[0] is ok


def test_cache_policy_response():
    p = CachePolicy()
    assert p.response_ok(LLMResponse(text="ok", model="m"))[0]
    assert not p.response_ok(LLMResponse(text="call 555-123-4567", model="m"))[0]
    assert not p.response_ok(LLMResponse(text="", model="m"))[0]
    assert not p.response_ok(LLMResponse(text="x", model="m", tool_calls=[{}]))[0]


async def test_semantic_cache_threshold_and_isolation():
    c = SemanticCache(MemoryVectorIndex(), HashEmbedder(), 0.7)
    base = req("ctx\n\nhow do I sort a list in python")
    await c.put(base, "auto", LLMResponse(text="sorted()", model="m"), "t1")
    near = req("ctx\n\nhow do I sort a list in python please")
    hit = await c.lookup(near, "auto")
    assert hit and hit[0].text == "sorted()" and hit[1]["trace"] == "t1"
    assert await c.get(req("ctx\n\nhow tall is mount everest"), "auto") is None
    assert await c.get(req("ctx\n\nhow do I sort a list in python", app="other"), "auto") is None
    assert await c.get(req("other ctx\n\nhow do I sort a list in python"), "auto") is None
    assert await c.get(req("ctx\n\nhow do I sort a list in python", meta={"prompt_version": "v2"}), "auto") is None
    assert context_key(base, "auto") != context_key(base, "strong")


# ---- stores ----
@pytest.mark.parametrize("kind", ["memory", "redis"])
async def test_kv_and_bucket(kind):
    if kind == "memory":
        kv = MemoryKV()
    else:
        fakeredis = pytest.importorskip("fakeredis")
        pytest.importorskip("lupa")
        kv = RedisKV(fakeredis.FakeAsyncRedis())
    await kv.set("k", "v", 10)
    assert await kv.get("k") == "v" and await kv.get("nope") is None
    assert await kv.incrby("n", 1.5, 10) == pytest.approx(1.5)
    assert await kv.incrby("n", 1.0) == pytest.approx(2.5)
    assert [await kv.take("b", 2, 0.0001) for _ in range(3)] == [True, True, False]


async def test_budget_states():
    b = BudgetManager(MemoryKV(), 0.8)
    app = AppPolicy(app_id="a", daily_budget_usd=1.0)
    assert await b.check(app) == "ok"
    await b.add("a", 0.85)
    assert await b.check(app) == "soft"
    await b.add("a", 0.2)
    assert await b.check(app) == "hard"


def test_forecast():
    from datetime import UTC, datetime

    assert forecast_month_end(10, [1, 3], datetime(2025, 1, 21, tzinfo=UTC)) == pytest.approx(30)


# ---- routing ----
CFG = {"rules": [{"name": "prem", "tag": "tier:premium", "use": "strong"}, {"name": "json", "capability": "json", "use": "strong"},
                 {"name": "short", "max_tokens": 20, "use": "cheap"}], "default": "strong"}


def test_rules_router():
    r = RulesRouter(CFG, "S", "C")
    assert r.route(req("hi"), ["*"]).model == "C"
    assert r.route(req("hi", meta={"tags": ["tier:premium"]}), ["*"]).reason == "rule:prem"
    assert r.route(req("hi", response_format={"type": "json_object"}), ["*"]).model == "S"
    assert r.route(req("word " * 100), ["*"]).reason == "rule:default"


def test_features_shape():
    assert handcrafted(req("x")).shape == (len(FEATURE_NAMES),)


def test_learned_router_learns_and_thresholds(tmp_path):
    reqs = [req("short q") for _ in range(30)] + [req("word " * 300) for _ in range(30)]
    y = [1] * 30 + [0] * 30
    lr = LearnedRouter.train(reqs, y, None, "S", "C", tau=0.5)
    assert lr.route(reqs[0], ["*"]).model == "C" and lr.route(reqs[-1], ["*"]).model == "S"
    lr.save(tmp_path / "r.joblib")
    lr2 = LearnedRouter.load(tmp_path / "r.joblib", HashEmbedder(), "S", "C", 1.01)
    assert lr2.route(reqs[0], ["*"]).model == "S"


def test_cascade_checks():
    c = CascadeRouter("S", "C", {"min_avg_logprob": -0.5, "uncertain_phrases": ["i don't know"]})
    r = lambda t, lp=None: LLMResponse(text=t, model="C", avg_logprob=lp)  # noqa: E731
    assert c.escalate_reason(req(), r("fine", -0.1)) is None
    assert c.escalate_reason(req(), r("")) == "empty"
    assert c.escalate_reason(req(), r("I don't know.")) == "self-reported-uncertainty"
    assert c.escalate_reason(req(), r("fine", -0.9)) == "low-logprob"
    j = req(response_format={"type": "json_object"})
    assert c.escalate_reason(j, r("nope")) == "schema"
    assert c.escalate_reason(j, r('```json\n{"a":1}\n```')) is None


# ---- providers ----
async def test_retry_then_fallback_and_breaker():
    mock = MockProvider()
    mock.faults["p1"] = {"error_rate": 1.0}
    br = CircuitBreaker(threshold=3, reset_s=100)
    p = ResilientProvider(mock, {"p1": ["p2"]}, retries=2, backoff_s=0, breaker=br)
    r = await p.complete(req(), "p1")
    assert r.model == "p2" and [m for m, _ in mock.calls] == ["p1"] * 3 + ["p2"]
    mock.calls.clear()
    await p.complete(req(), "p1")
    assert [m for m, _ in mock.calls] == ["p2"], "open breaker skips the failing provider"


async def test_non_retryable_is_not_retried_or_failed_over():
    mock = MockProvider()
    mock.faults["p1"] = {"error_rate": 1.0, "kind": "bad_request", "retryable": False}
    with pytest.raises(ProviderError):
        await ResilientProvider(mock, {"p1": ["p2"]}, backoff_s=0).complete(req(), "p1")
    assert len(mock.calls) == 1


async def test_timeout_and_allowlist():
    mock = MockProvider(latency_ms=200)
    p = ResilientProvider(mock, {"p1": ["p2"]}, retries=0, timeout_s=0.02)
    with pytest.raises(ProviderError) as e:
        await p.complete(req(), "p1", ["p1"])
    assert e.value.kind == "timeout" and {m for m, _ in mock.calls} == {"p1"}


def test_breaker_half_open():
    t = [0.0]
    b = CircuitBreaker(1, 10, lambda: t[0])
    b.record("x", False)
    assert not b.allow("x")
    t[0] = 11
    assert b.allow("x") and not b.allow("x")
    b.record("x", True)
    assert b.allow("x")


def test_litellm_error_mapping():
    class E(Exception):
        status_code = 429

    assert LiteLLMProvider.wrap(E()).kind == "rate_limit"
    E.status_code = 400
    assert LiteLLMProvider.wrap(E()).retryable is False


# ---- security ----
def test_redaction():
    s = "mail a@b.co key sk-abcdefghijklmnop card 4111 1111 1111 1111 ip 10.0.0.1"
    out = redact(s)
    assert "a@b.co" not in out and "sk-abc" not in out and "4111" not in out and "10.0.0.1" not in out
    assert has_pii(s) and not has_pii("version 3 of the 12 rules, ORD-12345")
    assert for_storage("x", "hash").startswith("sha256:") and for_storage("a@b.co", "full") == "a@b.co"
    d = scrub({"attrs": {"llmlens.prompt": "a@b.co", "other": ["c@d.co"], "n": 1}}, "hash")
    assert d["attrs"]["llmlens.prompt"].startswith("sha256:") and d["attrs"]["other"] == ["[EMAIL]"]


def test_ids_are_never_redacted():
    d = {"span_id": "4111111111111111", "trace_id": "4" * 32, "parent_id": "1234567890123456"}
    assert scrub(d, "redacted") == d


def test_keys_are_hashed():
    r = AppRegistry({"apps": {"a": {"key": "secret"}}})
    assert r.authenticate("Bearer secret").app_id == "a"
    assert r.authenticate("Bearer nope") is None and r.authenticate(None) is None
    assert "secret" not in json.dumps(r.apps["a"].model_dump())


def test_hash_embedder_normalised():
    v = HashEmbedder().encode(["hello world", ""])
    assert np.linalg.norm(v[0]) == pytest.approx(1.0) and np.linalg.norm(v[1]) == 0


def test_search_rows_resp2_and_resp3() -> None:
    """RediSearch replies differ by protocol; both must parse the same (found only against real Redis Stack)."""
    from llmlens.gateway.kv import search_rows

    resp2 = [1, b"llmlens:sem:a", [b"dist", b"0.01", b"value", b"v", b"label", b"l"]]
    resp3 = {b"total_results": 1, b"results": [{b"id": b"llmlens:sem:a", b"extra_attributes": {b"dist": b"0.01", b"value": b"v", b"label": b"l"}}]}
    want = [("llmlens:sem:a", {"dist": "0.01", "value": "v", "label": "l"})]
    assert search_rows(resp2) == want and search_rows(resp3) == want
    assert search_rows([2, b"k1", b"k2"]) == [("k1", {}), ("k2", {})]  # NOCONTENT
    assert search_rows([0]) == [] and search_rows({b"total_results": 0, b"results": []}) == []
