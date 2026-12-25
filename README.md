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
Run 2026-12-04 09:12:00. Strong `local/Qwen2.5-0.5B-Instruct-q4`, cheap `local/SmolLM2-135M-Instruct-int8`. Requests: {'W1': 100, 'W2': 33, 'W3': 10}. τ = 0.5, θ = 0.99, cascade log-probability threshold = -0.15. Pareto frontier (pooled): C1_cheap, C5_learned+cache, C6_full.
<!-- /table -->

Pooled over the three workloads. Quality is the mean of deterministic metrics (token F1, field F1, ROUGE-L), dominated by DocsQA because it has the most requests; per-workload tables are in [EVALUATION.md](docs/EVALUATION.md).

<!-- table:main -->
| Config | Quality [95% CI] | Δ vs strong (paired) [95% CI] | Cost saved vs strong | p50 | p95 | Cache hits | False hits / semantic hits | Escalated | Cheap share of calls |
|---|---|---|---|---|---|---|---|---|---|
| C0_strong | 0.478 [0.410, 0.547] | – | – | 15.08 s | 27.21 s | – | – | – | 0.0% |
| C1_cheap | 0.080 [0.063, 0.098] | -0.398 [-0.467, -0.329] | 65.9% | 4.65 s | 10.14 s | – | – | – | 100.0% |
| C2_rules | 0.358 [0.287, 0.431] | -0.120 [-0.162, -0.085] | 11.3% | 11.50 s | 27.20 s | – | – | – | 29.4% |
| C3_learned | 0.478 [0.410, 0.547] | +0.000 [+0.000, +0.000] | 0.0% | 15.08 s | 27.21 s | – | – | – | 0.0% |
| C4_cascade | 0.464 [0.396, 0.532] | -0.015 [-0.034, +0.000] | -31.0% | 19.58 s | 37.21 s | – | – | 97.9% | 2.1% |
| C5_learned+cache | 0.507 [0.438, 0.576] | +0.029 [+0.004, +0.059] | 46.7% | 10.85 s | 24.50 s | 40.6% | 0.0% | – | 0.0% |
| C6_full | 0.461 [0.400, 0.524] | -0.017 [-0.056, +0.021] | 56.9% | 6.37 s | 20.50 s | 40.6% | 0.0% | – | 0.0% |
<!-- /table -->

![Pareto chart](docs/IMAGES/pareto.png)

How to read this:

- **Routing saved nothing with this model pair.** The 135M model is too weak: it ignores the JSON instruction in TicketTriage entirely. The learned router correctly sends everything to the strong model, the cascade escalates almost everything and costs *more*, and the keyword rules lose quality.
- **All measured savings come from caching and token trimming.** The cache savings depend on how often the W1 stream repeats questions, which is a design choice of the workload.
- **Do not read the gain of C5 over C0 as caching improving quality.** A reworded question gets the cached answer to another wording, which the small model probably answered better. Repeats are also treated as independent, so that interval is too narrow.
- **The semantic cache missed its false-hit target** on labelled Quora pairs at every threshold tried (see EVALUATION.md section 4). Zero false hits in W1 reflects easy templated paraphrases and few semantic hits.

### Regression gate on real degradations

<!-- table:gate -->
| Change | Expected | Gate | Largest drop |
|---|---|---|---|
| no-op (same prompt) | pass | pass | token_f1 +0.000 [+0.000, +0.000] |
| prompt v3-degraded | fail | fail | token_f1 -0.183 [-0.306, -0.065] |
| broken retrieval | fail | fail | retrieval_hit -0.983 [-1.000, -0.950] |

Repeated paired bootstrap resamples of one run (real per-example scores, token F1 only):

| Case | n per run | Runs | Gate failed |
|---|---|---|---|
| noise: 5% of answers randomly re-scored | 60 | 200 | 0.0% |
| prompt v3-degraded | 60 | 200 | 74.5% |
| broken retrieval | 60 | 200 | 100.0% |
<!-- /table -->

### Judge calibration

<!-- table:judge -->
Judge `local/SmolLM2-360M-Instruct-q4`; labels: constructed (SQuAD gold), not human. 30 parseable verdicts, 27 unparseable. Accuracy 0.633, **κ = 0.286** (threshold 0.6), so the judge is **not trusted for gating**. Confusion: {'label0_judge0': 9, 'label0_judge1': 8, 'label1_judge0': 3, 'label1_judge1': 10}.

- Position bias: **not measurable: the judge gave no parseable pairwise verdict**.
- Verbosity bias: **too few parseable pairs to say anything (n = 1)**.
- Self-preference: judge-minus-F1 gap on its own outputs vs the strong model's +0.334 (n = 16 and 13).
- Human agreement: 34 parseable verdicts on human-graded answers (26 unparseable), accuracy 0.647, **κ = 0.253** (threshold 0.6), confusion {'label0_judge0': 7, 'label0_judge1': 6, 'label1_judge0': 6, 'label1_judge1': 15}.
<!-- /table -->

### Fault injection (simulated traffic, virtual time)

<!-- table:faults -->
| Fault | App | Detected | Median time to detect | Max | First alert names the right cause | Alerts on other apps |
|---|---|---|---|---|---|---|
| outage | sim-chat | 3/3 | 1 min | 1 min | 3/3 | 0 |
| rate_limit | sim-search | 3/3 | 1 min | 1 min | 3/3 | 0 |
| latency | summarizer | 3/3 | 1 min | 1 min | 3/3 | 0 |
| prompt_regression | tickettriage | 3/3 | 2 min | 2 min | 3/3 | 0 |
| prompt_regression | docsqa | 3/3 | 2 min | 2 min | 3/3 | 0 |
| retrieval_break | docsqa | 3/3 | 1 min | 1 min | 3/3 | 0 |
| cost_spike | sim-email | 3/3 | 1 min | 1 min | 3/3 | 0 |
| drift | sim-translate | 3/3 | 4 min | 4 min | 3/3 | 1 |

False alarms: 2 during pre-fault warm-up; 1 in 60 app-hours of stationary traffic (0.40 per app-day). virtual-time simulation with synthetic signals; detection granularity is one minute.
<!-- /table -->

### Gateway overhead

<!-- table:load -->
| Tracing | Scenario | Requests/s | Overhead p50 | Overhead p95 |
|---|---|---|---|---|
| tracing_off | sequential | 16 | 12.8 ms | 14.3 ms |
| tracing_off | concurrent | 234 | 18.9 ms | 124.7 ms |
| tracing_off | cache_hits | 297 | 3.0 ms | 4.5 ms |
| tracing_on | sequential | 16 | 13.1 ms | 14.4 ms |
| tracing_on | concurrent | 304 | 13.0 ms | 33.6 ms |
| tracing_on | cache_hits | 393 | 2.3 ms | 3.3 ms |

Mock provider latency 50 ms; client and server on the same machine; overhead includes loopback HTTP and the client.
<!-- /table -->

## Setup

```bash
cp .env.example .env      # mock models by default; set MODEL_* and provider keys for real ones
make up                   # gateway :8000, API :8001, apps :8002, dashboard :8080, MLflow :5000
```

Docker settings go in their own env file (your `.env` can stay on laptop settings): `LLMLENS_ENV_FILE=.env.docker docker compose up -d --build`. Copy `.env.example` to `.env.docker` first and change `ADMIN_API_KEY`.

Without Docker (what was used to build this):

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

- **Tested after the build:** `docker compose up` with mock models (all services, gateway → Redis Stack semantic cache → Postgres traces → dashboard through nginx), and the CI workflow on GitHub. **Never run:** hosted providers, the PR and nightly eval workflows. See [DECISIONS.md](docs/DECISIONS.md).
- **The judge is not trusted.** On 60 human-graded answers it agreed with the person at κ ≈ 0.25 (threshold 0.6) and could not be parsed on 26 of them, so judge and RAGAS metrics are reported but never gate. A larger judge model would need to be calibrated again.
- The gate is built to avoid false failures; a real drop close to `max_regression` can pass on small samples.
- Semantic-cache hits can be wrong. The measured false-hit rate is in the table; a stricter θ trades hits for safety.
- TicketTriage tickets are synthetic templates shared across splits, so learned-router results on them are optimistic.
- Paraphrases in W1 are templated (a prefix). Real paraphrases are harder to match and easier to confuse.
- Fault detection is measured on simulated signals that were designed alongside the detectors.
- The dashboard demo data (`simulate --seed-demo`) runs at a quarter of normal traffic with relaxed `min_samples`, so it shows many more open alerts than the fault report would predict. Low traffic makes the detectors noisy. The demo's "saved by cache" tile reads $0 because simulated spans do not record savings.
- Gateway overhead was measured on Windows, where timer resolution (about 15 ms) may inflate the non-cached overhead. The cache-hit row has no sleep, so it is the cleaner measure.
- The gate-validation rates come from bootstrap resamples of one 60-example run, not from independent runs.
- Alert rules, budgets and online sampling changed through the API do not reach running processes; edit the YAML and restart.

## Data

SQuAD v1.1 (CC BY-SA 4.0) excerpts for DocsQA, DialogSum excerpts for Summarizer (check its licence before commercial use), synthetic tickets, and Quora duplicate pairs (kept out of Git). Prices are configurable and dated in `config/pricing.yaml`.
