# LLMLens

**An LLMOps platform: an OpenAI-compatible gateway that routes and caches, tracing for every step, and evals-as-code that block quality regressions.**

## Why

A prompt edit that looks harmless can halve answer quality, and nobody notices until users complain. A router can cut cost while quietly making answers worse. LLMLens always shows cost, latency and quality **together**, with confidence intervals. The DocsQA app has a deliberately bad prompt (`v3-degraded`); the gate experiment below shows what happens when it is proposed.

```
apps ──► gateway: limits → exact cache → semantic cache → router → provider (retry, breaker, fallback) → cost
              │ OpenTelemetry spans (async)
              ▼
        platform API ──► PostgreSQL ◄── worker: online eval, drift/regression detectors, alerts
              ▲
   React dashboard        CLI + GitHub Actions: golden sets, judge, statistical gate, record/replay
```

More: [architecture](docs/ARCHITECTURE.md) · [evaluation](docs/EVALUATION.md) · [runbook](docs/RUNBOOK.md) · [decisions and deviations](docs/DECISIONS.md)

## Read this before the numbers

- The models are **tiny and local** (quantized, on a busy laptop CPU). No API keys were available. "Strong" means "stronger than the other one"; absolute quality is low.
- **Cost uses shadow prices** proportional to parameter count. Savings are relative to those, not to any provider's prices.
- Latency is sequential CPU inference recorded while other jobs ran on the machine, plus gateway overhead measured on replay. Treat it as indicative.
- Workloads are small (see the run line). Intervals are wide; overlapping intervals mean "not shown to differ".

## Results

<!-- table:meta -->
Run 2026-12-04 04:30:00. Strong `local/Qwen2.5-0.5B-Instruct-q4`, cheap `local/SmolLM2-135M-Instruct-int8`. Requests: {'W1': 100, 'W2': 33, 'W3': 10}. τ = 0.5, θ = 0.99, cascade log-probability threshold = -0.15. Pareto frontier (pooled): C1_cheap, C5_learned+cache, C6_full.
<!-- /table -->

Pooled over the three workloads. Quality is the mean of deterministic metrics (token F1, field F1, ROUGE-L), dominated by DocsQA because it has the most requests; per-workload tables are in [EVALUATION.md](docs/EVALUATION.md).

<!-- table:main -->
| Config | Quality [95% CI] | Δ vs strong (paired) [95% CI] | Cost saved vs strong | p50 | p95 | Cache hits | False hits / semantic hits | Escalated | Cheap share of calls |
|---|---|---|---|---|---|---|---|---|---|
| C0_strong | 0.478 [0.410, 0.547] | – | – | 15.08 s | 27.20 s | – | – | – | 0.0% |
| C1_cheap | 0.080 [0.063, 0.098] | -0.398 [-0.467, -0.329] | 65.9% | 4.65 s | 10.14 s | – | – | – | 100.0% |
| C2_rules | 0.358 [0.287, 0.431] | -0.120 [-0.162, -0.085] | 11.3% | 11.50 s | 27.20 s | – | – | – | 29.4% |
| C3_learned | 0.478 [0.410, 0.547] | +0.000 [+0.000, +0.000] | 0.0% | 15.08 s | 27.21 s | – | – | – | 0.0% |
| C4_cascade | 0.464 [0.396, 0.532] | -0.015 [-0.034, +0.000] | -31.0% | 19.58 s | 37.21 s | – | – | 97.9% | 2.1% |
| C5_learned+cache | 0.507 [0.438, 0.576] | +0.029 [+0.004, +0.059] | 46.7% | 10.81 s | 24.50 s | 40.6% | 0.0% | – | 0.0% |
| C6_full | 0.461 [0.400, 0.524] | -0.017 [-0.056, +0.021] | 56.9% | 6.46 s | 20.50 s | 40.6% | 0.0% | – | 0.0% |
<!-- /table -->

![Pareto chart](docs/IMAGES/pareto.png)

How to read this:

- **Routing saved nothing with this model pair.** The 135M model is too weak: it ignores the JSON instruction in TicketTriage entirely. The learned router correctly sends everything to the strong model, the cascade escalates almost everything and costs *more*, and the keyword rules lose quality.
- **All measured savings come from caching and token trimming.** The cache savings depend on how often the W1 stream repeats questions, which is a design choice of the workload.
- **Do not read the gain of C5 over C0 as caching improving quality.** A reworded question gets the cached answer to another wording, which the small model probably answered better. Repeats are also treated as independent, so that interval is too narrow.
- **The semantic cache missed its false-hit target** on labelled Quora pairs at every threshold tried (see EVALUATION.md section 4). Zero false hits in W1 reflects easy templated paraphrases and few semantic hits.

### Regression gate on real degradations

<!-- table:gate -->
_Not run yet._
<!-- /table -->

### Judge calibration

<!-- table:judge -->
_Not run yet._
<!-- /table -->

### Fault injection (simulated traffic, virtual time)

<!-- table:faults -->
_Not run yet._
<!-- /table -->

### Gateway overhead

<!-- table:load -->
_Not run yet._
<!-- /table -->

## Setup

```bash
cp .env.example .env      # mock models by default; set MODEL_* and provider keys for real ones
make up                   # gateway :8000, API :8001, apps :8002, dashboard :8080, MLflow :5000
```

Without Docker (what was actually used to build this):

```bash
python -m venv .venv && . .venv/bin/activate      # Windows: .venv\Scripts\activate
make setup                                        # or: pip install -e ".[embeddings,local,evals,dev]"
make test
DATABASE_URL=sqlite:///llmlens.db make seed
DATABASE_URL=sqlite:///llmlens.db uvicorn --factory llmlens.api.app:main --port 8001
cd frontend && npm ci && npm run dev
```

Use it from any OpenAI client:

```python
from openai import OpenAI
c = OpenAI(api_key="dev-docsqa", base_url="http://localhost:8000/v1")
c.chat.completions.create(model="auto", temperature=0, messages=[{"role": "user", "content": "hello"}])
```

Reproduce: `make bench` (replays the committed recordings), `make eval-smoke`, `make calibrate`, `make simulate`, `make load-smoke`, `make report`. `make bench-record` calls the models again.

## Limitations and residual risks

- **Not run on the build machine:** Docker Compose, GitHub Actions, the RediSearch vector index, hosted providers. See [DECISIONS.md](docs/DECISIONS.md).
- **No human labels yet.** Judge agreement is measured against constructed labels, so judge and RAGAS metrics do not gate.
- The gate is built to avoid false failures; a real drop close to `max_regression` can pass on small samples.
- Semantic-cache hits can be wrong. The measured false-hit rate is in the table; a stricter θ trades hits for safety.
- TicketTriage tickets are synthetic templates shared across splits, so learned-router results on them are optimistic.
- Paraphrases in W1 are templated (a prefix). Real paraphrases are harder to match and easier to confuse.
- Fault detection is measured on simulated signals that were designed alongside the detectors.
- Alert rules, budgets and online sampling changed through the API do not reach running processes; edit the YAML and restart.

## Data

SQuAD v1.1 (CC BY-SA 4.0) excerpts for DocsQA, DialogSum excerpts for Summarizer (check its licence before commercial use), synthetic tickets, and Quora duplicate pairs (kept out of Git). Prices are configurable and dated in `config/pricing.yaml`.
