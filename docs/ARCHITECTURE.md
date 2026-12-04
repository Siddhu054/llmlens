# Architecture

```
apps (docsqa, tickettriage, summarizer, 7 simulated)
   │ OpenAI-compatible HTTP + W3C traceparent
   ▼
gateway  ── limits ─ token optimization ─ exact cache ─ semantic cache ─ router ─ resilient provider ─ accounting
   │ spans (batched, off the request path; disk buffer when the store is down)
   ▼
platform API (ingest + dashboard) ─► PostgreSQL ◄─ worker: online eval, rollups, detectors, alerts
   ▲
React dashboard        CLI / GitHub Actions: evals-as-code, gate, bench
```

| Interface (`interfaces.py`) | Implementations |
|---|---|
| `LLMProvider` | `MockProvider`, `LiteLLMProvider`, `LocalHFProvider`, `RecordReplayProvider` (wrapped by `ResilientProvider`) |
| `Cache` | `ExactCache`, `SemanticCache` over `MemoryKV`/`RedisKV` and `MemoryVectorIndex`/`RedisVectorIndex` |
| `Router` | `FixedRouter`, `RulesRouter`, `LearnedRouter`, `CascadeRouter` |
| `Evaluator` | `Deterministic`, `Judge`, `RagasEvaluator` |
| `TraceStore` | `SqlTraceStore` |
| `Notifier` | `DbNotifier`, `LogNotifier`, `WebhookNotifier`, `EmailNotifier` (stub) |

The request pipeline is one file: [pipeline.py](../src/llmlens/gateway/pipeline.py). Detectors are configured in [alerts.yaml](../config/alerts.yaml) and driven by [monitor.py](../src/llmlens/detect/monitor.py).
