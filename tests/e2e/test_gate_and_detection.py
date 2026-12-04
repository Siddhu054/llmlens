"""End to end: the eval gate on a tiny dataset, and fault detection on simulated traffic."""
import pytest

from llmlens.evals.runner import CostBudgetExceeded, persist, run_eval
from llmlens.gateway.providers import MockProvider
from llmlens.ingest.models import EvalResult
from llmlens.interfaces import LLMRequest, RequestMeta
from tools.traffic_sim import Fault, Sim, run, stack

EX = [{"id": f"e{i}", "input": f"q{i}", "gold": [f"answer {i}"]} for i in range(80)]
CFG = {"app": "toy", "dataset": "-", "evaluators": [{"name": "token_f1", "type": "deterministic"}], "gate": {}}


def target(ex):
    return LLMRequest(messages=[{"role": "user", "content": ex["input"]}], meta=RequestMeta(prompt_version="v1")), {}


def answering(wrong):
    def f(req, model):
        i = int(req.last_user()[1:])
        return "nonsense" if i % 100 < wrong else f"answer {i}"
    return MockProvider(f)


async def go(wrong, baseline=None, cfg=CFG):
    return await run_eval("toy", answering(wrong), model="mock/strong", examples=EX, cfg=cfg, target=target, baseline=baseline, use_baseline=False)


async def test_gate_end_to_end(store):
    base, _ = await go(4)
    same, g = await go(4, base)
    assert g.passed and same["scores"] == base["scores"]
    run2, g = await go(5, base)
    assert g.passed, "one extra wrong answer out of 80 is within noise"
    run3, g = await go(30, base)
    assert not g.passed and "credibly" in g.metrics[0].reason
    rid = persist(run3, g, store)
    with store.session() as db:
        assert db.query(EvalResult).filter_by(run_id=rid).count() == 80


async def test_eval_cost_cap():
    with pytest.raises(CostBudgetExceeded):
        await go(0, cfg={**CFG, "cost_budget": {"max_cost_per_run_usd": 1e-9}})


@pytest.mark.parametrize("kind,app,rules", [("outage", "sim-chat", {"error_spike"}), ("cost_spike", "sim-email", {"cost_spike", "token_spike"}),
                                            ("retrieval_break", "docsqa", {"retrieval_drop"})])
async def test_faults_detected_and_quiet_before(kind, app, rules):
    sim = Sim(seed=11, apps=[app], faults=[Fault(kind, app, 20 * 60, 30 * 60)])
    fired = await run(sim, 26, *stack(1))
    assert not [a for a in fired if a["minute"] <= 20]
    assert rules & {a["rule"] for a in fired if a["minute"] <= 24}
