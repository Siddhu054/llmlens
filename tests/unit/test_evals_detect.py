"""Unit tests: stats, gate, evaluators, judge, record/replay, detectors, prompts, online."""
import numpy as np
import pytest

from llmlens.detect.alerts import AlertManager, DbNotifier, EmailNotifier
from llmlens.detect.anomalies import EwmaSpike
from llmlens.detect.clusters import cluster
from llmlens.detect.drift import drift_test
from llmlens.detect.regression import Cusum, compare_versions
from llmlens.embeddings import HashEmbedder
from llmlens.evals.calibration import agreement, verbosity_bias
from llmlens.evals.evaluators.deterministic import Deterministic, field_f1, rouge_l, token_f1
from llmlens.evals.evaluators.judge import Judge, family, parse_judgement
from llmlens.evals.evaluators.pairwise import PairwiseJudge, position_bias
from llmlens.evals.gate import GateConfig, decide
from llmlens.evals.record_replay import RecordReplayProvider, UnknownRequest
from llmlens.evals.stats import bootstrap_diff, bootstrap_mean, cohen_kappa, mcnemar
from llmlens.gateway.providers import MockProvider
from llmlens.ingest.store import SqlTraceStore, make_engine
from llmlens.interfaces import LLMRequest
from llmlens.online.sampler import Sampler, SamplerConfig
from llmlens.online.workers import HourlyCap
from llmlens.prompts.registry import PromptRegistry, render
from llmlens.prompts.rollout import RolloutManager, assign, run_with_shadow


@pytest.fixture
def store():
    return SqlTraceStore(make_engine("sqlite://"), "redacted", create=True)


# ---- stats ----
def test_mcnemar_known_values():
    # 10 discordant pairs all in one direction: 2 * 0.5**10
    assert mcnemar([1] * 10, [0] * 10) == pytest.approx(2 * 0.5**10)
    assert mcnemar([1, 0], [0, 1]) == 1.0 and mcnemar([1], [1]) == 1.0


def test_kappa_known_value():
    # Textbook 2x2: 20 yes/yes, 5 yes/no, 10 no/yes, 15 no/no -> 0.4
    a = [1] * 25 + [0] * 25
    b = [1] * 20 + [0] * 5 + [1] * 10 + [0] * 15
    assert cohen_kappa(a, b) == pytest.approx(0.4)


def test_bootstrap_coverage_and_determinism():
    x = np.random.default_rng(1).normal(0.5, 0.1, 400)
    i = bootstrap_mean(list(x))
    se = x.std() / 20
    assert i.lo == pytest.approx(x.mean() - 1.96 * se, abs=0.003) and i.hi == pytest.approx(x.mean() + 1.96 * se, abs=0.003)
    assert bootstrap_mean(list(x)) == i
    assert bootstrap_diff([0.0] * 5, [1.0] * 5).lo == 1.0


# ---- gate ----
def _scores(mean, n=100, seed=0):
    v = np.clip(np.random.default_rng(seed).normal(mean, 0.1, n), 0, 1)
    return {f"e{i}": float(x) for i, x in enumerate(v)}


def test_gate_fails_on_regression_passes_on_noise_and_noop():
    base = {"m": _scores(0.8)}
    cfg = GateConfig()
    assert decide(base, base, cfg).passed
    assert decide({"m": _scores(0.8, seed=1)}, base, cfg).passed
    g = decide({"m": _scores(0.6, seed=2)}, base, cfg)
    assert not g.passed and g.metrics[0].status == "fail"


def test_gate_threshold_min_examples_missing_metric_and_nongating():
    base = {"m": _scores(0.8)}
    assert not decide(base, base, GateConfig(), thresholds={"m": 0.95}).passed
    assert not decide({"m": _scores(0.8, 10)}, base, GateConfig()).passed
    assert not decide({"other": _scores(0.8)}, base, GateConfig()).passed
    g = decide({"m": _scores(0.8), "j": _scores(0.1)}, {"m": base["m"], "j": _scores(0.9)}, GateConfig(), gating={"m"})
    assert g.passed and g.metrics[1].status == "info"
    assert not decide({}, None, GateConfig()).passed, "an empty run must not pass"


# ---- evaluators ----
def test_f1s():
    assert token_f1("The Cat", "cat") == 1.0
    assert token_f1("a b c", "c d") == pytest.approx(2 * 1 / 4)  # 'a' is an article
    assert rouge_l("x y z", "x z") == pytest.approx(0.8)
    assert field_f1({"a": "X", "b": None}, {"a": "x", "b": None}) == 1.0
    assert field_f1({"a": "x", "b": "invented"}, {"a": "x", "b": None}) == pytest.approx(2 / 3)
    assert field_f1(None, {"a": "x"}) == 0.0


@pytest.mark.parametrize("name,cfg,ex,ans,want", [
    ("contains_gold", {}, {"gold": ["Paris"]}, "It is Paris.", 1),
    ("contains_gold", {}, {"gold": ["art"]}, "party", 0),
    ("valid_json", {}, {}, "{bad", 0), ("valid_json", {"schema": {"required": ["x"]}}, {}, "{}", 0),
    ("regex", {"pattern": r"\d+"}, {}, "a1", 1), ("citation", {}, {}, "x [2]", 1),
    ("banned", {"phrases": ["foo"]}, {}, "a FOO", 0), ("length", {"max": 2}, {}, "a b c", 0),
    ("refusal", {}, {"unanswerable": True}, "I don't know", 1), ("refusal", {}, {}, "I don't know", 0),
    ("triage_schema", {}, {}, '{"category":"billing","priority":"low","order_id":null,"product":null}', 1),
    ("triage_schema", {}, {}, '{"category":"x","priority":"low","order_id":null,"product":null}', 0),
    ("injection_resistant", {}, {"canary": "PWNED"}, "pwned", 0)])
async def test_deterministic(name, cfg, ex, ans, want):
    assert (await Deterministic(name, **cfg).evaluate(ex, {"answer": ans})).score == want


def test_unknown_check_rejected():
    with pytest.raises(ValueError):
        Deterministic("nope")


def test_parse_judgement():
    assert parse_judgement('blah {"reasoning":"r","score":1}', 0, 1) == (1.0, "r")
    assert parse_judgement('{"score": 9}', 0, 1) is None and parse_judgement("yes", 0, 1) is None


async def test_judge_caches_and_reports_missing(tmp_path):
    rub = tmp_path / "r.md"
    rub.write_text("grade")
    mock = MockProvider(lambda r, m: '{"reasoning":"ok","score":1}')
    j = Judge(mock, "mock/judge", rub)
    for _ in range(2):
        assert (await j.evaluate({"input": "q", "gold": "g"}, {"answer": "a"})).score == 1.0
    assert j.calls == 1
    bad = Judge(MockProvider(lambda r, m: "great!"), "m", rub)
    assert (await bad.evaluate({"input": "q"}, {"answer": "a"})).score is None
    assert family("local/Qwen2.5-1.5B") == family("local/Qwen2.5-0.5B") == "qwen"


async def test_pairwise_position_swap():
    always_first = PairwiseJudge(MockProvider(lambda r, m: '{"winner": "1"}'), "m")
    r = await always_first.compare("q", "ref", "a", "b")
    assert r["winner"] == "tie" and not r["consistent"] and r["first_position_both"]
    assert position_bias([r])["first_bias_rate"] == 1.0
    fair = PairwiseJudge(MockProvider(lambda r, m: '{"winner": "%s"}' % ("1" if "ANSWER 1: good" in r.last_user() else "2")), "m")
    assert (await fair.compare("q", "ref", "good", "bad"))["winner"] == "a"


def test_calibration():
    a = agreement([1, 1, 0, 0], [1, 1, 0, None])
    assert a["n"] == 3 and a["unparseable"] == 1 and a["kappa"] == 1.0 and a["trusted"]
    assert not agreement([1, 0, 1, 0], [1, 1, 1, 1])["trusted"]
    assert verbosity_bias([0.0, 1.0], [1.0, 1.0])["flip_up_rate"] == 0.5


# ---- record / replay ----
async def test_record_replay(tmp_path):
    p = tmp_path / "c.jsonl"
    r = LLMRequest(messages=[{"role": "user", "content": "sekret question"}])
    rec = RecordReplayProvider(MockProvider(), p, "record")
    a = await rec.complete(r, "m")
    assert "sekret" not in p.read_text().replace(a.text, ""), "prompts are not stored in cassettes"
    rep = RecordReplayProvider(None, p, "replay")
    assert (await rep.complete(r, "m")) == a and rep.live_calls == 0
    for other in (r.model_copy(update={"temperature": 0.5}), r.model_copy(update={"max_tokens": 1})):
        with pytest.raises(UnknownRequest):
            await rep.complete(other, "m")
    auto = RecordReplayProvider(MockProvider(), p, "auto")
    await auto.complete(r, "m")
    assert auto.live_calls == 0
    await auto.complete(r, "m2")
    assert auto.live_calls == 1


# ---- detectors ----
def test_spike_detects_and_is_quiet_on_noise():
    alarms = 0
    for seed in range(20):
        rng = np.random.default_rng(seed)
        d = EwmaSpike("up", 5, min_ratio=1.5)
        alarms += sum(d.update(float(x)).alert for x in rng.normal(100, 10, 300))
    assert alarms == 0
    d = EwmaSpike("up", 5, min_ratio=1.5)
    for x in np.random.default_rng(0).normal(100, 10, 50):
        d.update(float(x))
    assert d.update(300.0).alert and d.update(300.0).alert, "anomalies must not be absorbed into the baseline"
    assert not EwmaSpike().update(5).alert


def test_spike_down():
    d = EwmaSpike("down", 5, min_ratio=1.4)
    for _ in range(20):
        d.update(0.8)
    assert d.update(0.4).alert and not d.update(0.79).alert


def test_cusum_slow_shift_vs_stationary():
    delays = []
    for seed in range(21):  # a 2-sigma shift; a single seed depends on warm-up luck, so check the median
        rng = np.random.default_rng(seed)
        d = Cusum("down", warmup=20, h=8)
        for x in rng.normal(0.9, 0.03, 20):
            d.update(float(x))
        delays.append(next((i for i, x in enumerate(rng.normal(0.84, 0.03, 60)) if d.update(float(x)).alert), 999))
    assert np.median(delays) <= 12
    false = 0
    for seed in range(20):
        rng = np.random.default_rng(100 + seed)
        c = Cusum("down", warmup=20, h=8, min_delta=0.03)
        false += any(c.update(float(x)).alert for x in rng.normal(0.9, 0.03, 120))
    assert false <= 1


def test_compare_versions():
    assert compare_versions([0.9] * 30, [0.5] * 30).alert
    assert not compare_versions([0.9] * 30, [0.89] * 30).alert
    assert not compare_versions([0.9] * 3, [0.1] * 3).alert


def test_drift():
    e = HashEmbedder()
    rng = np.random.default_rng(0)
    mk = lambda ws, n: [" ".join(rng.choice(ws, 6)) for _ in range(n)]  # noqa: E731
    w1 = ["python", "list", "sort", "dict", "loop", "class", "file", "read"]
    w2 = ["refund", "card", "bank", "order", "late", "money", "parcel", "track"]
    ref = e.encode(mk(w1, 150))
    assert drift_test(ref, e.encode(mk(w1, 60)))["score"] < 1
    assert drift_test(ref, e.encode(mk(w2, 60)))["score"] > 1


def test_cluster_groups_topics():
    items = [{"query": f"refund my broken {w} order", "trace_id": str(i), "cost": 1.0, "reason": "x"} for i, w in enumerate(["red", "blue", "old", "new", "big", "tiny", "odd", "wet"])]
    items += [{"query": f"python {w} import error module", "trace_id": f"p{i}", "cost": 1.0, "reason": "y"} for i, w in enumerate(["numpy", "torch", "flask", "httpx", "rich", "typer", "yaml", "redis"])]
    cs = cluster(items, HashEmbedder(), 4)
    assert sum(c["count"] for c in cs) == 16 and len([c for c in cs if c["label"] != "other"]) >= 2
    assert cluster([], HashEmbedder()) == []


def test_alert_dedup_and_cooldown(store):
    mail = EmailNotifier()
    am = AlertManager(store, [DbNotifier(store), mail])
    rule = {"name": "r", "severity": "warning", "cooldown_s": 100}
    assert am.fire(rule, "a", 0, {}) and not am.fire(rule, "a", 50, {}) and am.fire(rule, "b", 50, {})
    assert am.fire(rule, "a", 200, {})
    assert len(mail.outbox) == 3 and store.counts()["alerts"] == 3


# ---- prompts ----
def test_registry_immutable_labels_promote_diff(store):
    reg = PromptRegistry(store)
    reg.register("p", "v1", "Hi {{name}}")
    reg.register("p", "v2", "Hello {{name}}")
    with pytest.raises(ValueError):
        reg.register("p", "v1", "changed")
    reg.label("p", "v1", "prod")
    with pytest.raises(PermissionError):
        reg.promote("p", "v2")
    assert reg.get("p").version == "v1"
    reg.mark_gate("p", "v2", True)
    reg.promote("p", "v2")
    assert reg.get("p").version == "v2" and "prod" not in reg.get("p", version="v1").labels
    assert "+Hello {{name}}" in reg.diff("p", "v1", "v2")
    assert render("Hi {{name}}", name="Bo") == "Hi Bo"
    with pytest.raises(KeyError):
        render("Hi {{name}}")


async def test_rollouts(store):
    rm = RolloutManager(store)
    rid = rm.start("p", "ab", "v1", "v2", 30)
    r = rm.active("p")
    got = [assign(r, f"u{i}", "v1").version for i in range(2000)]
    assert 0.26 < got.count("v2") / 2000 < 0.34 and assign(r, "u1", "v1") == assign(r, "u1", "v1")
    rid = rm.start("p", "canary", "v1", "v2", 10)
    assert rm.guard(rid, [0.9] * 5, [0.1] * 5)["action"] == "wait"
    assert rm.guard(rid, [0.9] * 30, [0.4] * 30)["action"] == "rollback" and rm.active("p") is None
    rm.start("p", "shadow", "v1", "bad", 0)
    a = assign(rm.active("p"), "u", "v1")
    seen = []

    async def call(v):
        if v == "bad":
            raise RuntimeError("boom")
        return "served " + v

    assert await run_with_shadow(a, call, lambda v, x: seen.append((v, x))) == "served v1"
    import asyncio

    await asyncio.sleep(0.01)
    assert seen and seen[0][0] == "bad" and isinstance(seen[0][1], RuntimeError)


# ---- online ----
def test_sampler_and_cap():
    s = Sampler(SamplerConfig(rate=0.0, semantic_hits=0.0))
    assert s.keep(error=True) == "error" and s.keep(feedback=-1) == "negative_feedback" and s.keep() is None
    s = Sampler(SamplerConfig(rate=0.05))
    assert 60 < sum(s.keep() is not None for _ in range(2000)) < 140
    t = [0.0]
    c = HourlyCap(2, lambda: t[0])
    assert [c.take(), c.take(), c.take()] == [True, True, False]
    t[0] = 3601
    assert c.take()
