# Decisions and deviations from the spec

## Environment constraints (build machine: Windows 11, 8 GB RAM, CUDA not available to PyTorch, Docker only after the build, no `make`, no LLM API keys)

1. **Nothing in section 3 was replaced.** PostgreSQL, Redis Stack, MLflow, LiteLLM, RAGAS and the rest remain the deployment choices. For tests and laptop runs there are extra back-ends behind the same interfaces: SQLite for the store, and in-memory key-value and vector stores for Redis.
2. **Verified vs. not verified.**
   - PostgreSQL: migrations, JSONB, ingestion and rollups are tested against a real embedded server (`pixeltable-pgserver`).
   - Redis key-value and the Lua token bucket: tested with `fakeredis`.
   - **Docker Compose** (tested after the build, mock models, `hash` embedder because Docker had 2 GB RAM): all services start, migrations apply, requests flow from the gateway through the Redis Stack semantic cache into Postgres, and the dashboard reads them through nginx. This run found two bugs that the in-memory test doubles could not:
     the RediSearch reply arrives in RESP3 (map) form, which broke every semantic-cache lookup (the gateway failed open, so only logs showed it); the dashboard's admin key was never passed to nginx; and when an app and the gateway exported spans of one trace at the same moment, both inserted the trace row and the second batch was lost (a check-then-insert race SQLite never shows). All three are fixed with regression tests (both reply formats; 80 concurrent span writes on real PostgreSQL). After the fix, 60 concurrent app requests in Compose gave 60 complete traces and no errors. The Dockerfile now installs dependencies before copying the code, so a code change rebuilds in seconds instead of minutes.
   - **GitHub Actions:** the CI workflow passes on GitHub. The PR and nightly eval workflows have not run yet.
   - **Never executed:** calls to hosted providers through LiteLLM.
3. **Real but small local models.** No API keys were available, so the benchmark runs quantized ONNX models on CPU (`LocalOnnxProvider`): Qwen2.5-0.5B-Instruct q4 (strong), SmolLM2-135M-Instruct int8 (cheap) and SmolLM2-360M-Instruct q4 (judge; a different family from the strong model but **the same family as the cheap one**). "Strong" is relative: absolute quality is far below hosted models.
4. **Shadow prices.** Local models have no API price. `config/pricing.yaml` holds illustrative prices proportional to parameter count. Savings are therefore *relative to those prices*.
5. **llama.cpp was considered and not used** (running the downloaded binary was not permitted). `transformers` on CPU was too slow.
6. **Latency numbers are not clean.** Recording shared the CPU and nearly exhausted RAM with other processes, so latencies show paging and contention. Compare token cost and quality, not absolute seconds.

## Design deviations

| Spec | Built | Why |
|---|---|---|
| DocsQA over library documentation, 100–150 reviewed pairs | SQuAD v1.1 questions (120) over 250 passages, top-3 retrieval | Independent human-written questions and gold spans. The assistant could not supply human review, and writing both questions and answers itself would be circular |
| W1 ~1000, W2 ~1000, W3 ~300 requests | See sizes in the README | CPU only (10–20 s per strong call), one night. Sizes are constants in `bench/runner.py` |
| Judge and RAGAS as headline quality | Deterministic metrics (token F1, field F1, ROUGE-L) are headline | A judge is not trusted until calibrated (section 8.4) |
| Human labels (50–80 per rubric) | Grading sheet is generated; labels are **not** pre-filled. Calibration uses constructed labels, marked as such | Model-made "human" labels would be fabricated |
| Full datasets | TicketTriage 75, Summarizer 20 (gate `min_examples` 15); gate validation on 60 DocsQA examples | Same time limit. These sizes detect only large regressions |
| Prompt-version and optimizer ablations per app | DocsQA only; judge model compared on DocsQA test only; C6 excludes output control | Time limit |
| `rollups_1m`, `rollups_1h` | One `rollups` table with a resolution column | Same data, one model |
| `ingest-api` and `dashboard-api` | One FastAPI service | Same database, less to operate |
| RQ/Celery workers | One asyncio worker process | Allowed by the spec; the database is the queue |
| Langfuse, Prometheus, Grafana | Prometheus/Grafana compose profile and `/metrics` with default process metrics; no Langfuse | Optional in the spec; not built |
| GenAI attributes | `gen_ai.operation.name`, `gen_ai.provider.name`, `gen_ai.usage.*` | Names from the OpenTelemetry GenAI conventions; check them against the current spec before relying on interoperability |
| Global OTel provider | Private tracer provider | FastAPI now emits its own spans to the global provider, which polluted traces |

## Behaviour worth knowing

- **Cache key uses the requested model** (often `auto`), because lookup happens before routing.
- **Semantic context key** covers app, prompt version, KB version, model, system prompt and retrieved-chunk signature. A paraphrase that retrieves other chunks is a miss by design.
- **Budget and rate-limit stores fail open** when Redis is unavailable, so an outage does not stop user traffic. Choose otherwise if cost is the bigger risk.
- **Fallback stays inside the app's allow-list.** Non-retryable errors (bad request) do not fail over.
- **Gate rule**: fail when the whole confidence interval of the drop is above `max_regression`. Safe against noise, but a true drop near the limit passes on small samples (see the false-pass table in EVALUATION.md).
- **Online quality trends use only the random sample.** Error and feedback traces are oversampled for review, and mixing them in would bias the trend.
- `PUT /budgets`, `PUT /alerts/rules` and `POST /online/config` store or hold values in the API; gateway and worker read YAML at start-up, so **changes there do not take effect until the config files are edited and the processes restarted**.
- The LiteLLM provider has unit tests for error mapping only.

## Optional parts not built
Agent-trace evaluation, ClickHouse, bandit routing, the GitLab CI variant, a demo video, and all of section 17.
