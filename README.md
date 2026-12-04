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
<!-- /table -->

Pooled over the three workloads. Quality is the mean of deterministic metrics (token F1, field F1, ROUGE-L), dominated by DocsQA because it has the most requests; per-workload tables are in [EVALUATION.md](docs/EVALUATION.md).

<!-- table:main -->
<!-- /table -->

![Pareto chart](docs/IMAGES/pareto.png)

### Regression gate on real degradations

<!-- table:gate -->
<!-- /table -->

### Judge calibration

<!-- table:judge -->
<!-- /table -->

### Fault injection (simulated traffic, virtual time)

<!-- table:faults -->
<!-- /table -->

### Gateway overhead

<!-- table:load -->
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
- Paraphrases in W1 are templated (lower-casing, a prefix). Real paraphrases are harder to match and easier to confuse.
- Fault detection is measured on simulated signals that were designed alongside the detectors.
- Alert rules, budgets and online sampling changed through the API do not reach running processes; edit the YAML and restart.

## Data

SQuAD v1.1 (CC BY-SA 4.0) excerpts for DocsQA, DialogSum excerpts for Summarizer (check its licence before commercial use), synthetic tickets, and Quora duplicate pairs (kept out of Git). Prices are configurable and dated in `config/pricing.yaml`.
