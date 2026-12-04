# Runbook

| Alert | First checks | Usual action |
|---|---|---|
| `error_spike` | Evidence → error types and models. One model only: provider outage. `rate_limit`: quota | Fallback should already be serving; raise quota or remove the model from the app's allow-list |
| `latency_spike` | TTFT vs total latency, model mix, prompt size | Route more to the cheap model; lower timeouts |
| `cost_spike` / `token_spike` | Prompt versions in the evidence, example traces | Roll back the prompt; lower `limits.max_output_tokens`; tighten the budget |
| `quality_drop` / `schema_failures` | Prompt versions, failing-query clusters | Promote the previous version: `llmlens prompts promote <name> <version>` |
| `retrieval_drop` | Retrieval span scores and chunk ids | Check the index build and knowledge-base version |
| `query_drift` | Compare recent traces with older ones | Extend the golden set; retrain the router; re-tune the cache threshold |

**Update a baseline on purpose:** `llmlens baseline update --app docsqa --reason "..."`, commit `evals/baselines/`, and explain the diff in the pull request. Protect that folder with CODEOWNERS.

**Promote a prompt:** merge → `llmlens prompts sync --label staging` → `llmlens prompts gate <name> <version>` → `llmlens prompts promote <name> <version>`. Promotion fails unless the gate passed on that exact version.

**Re-record cassettes after a prompt change:** `llmlens eval smoke --mode auto` (calls live models for changed inputs only), then commit `evals/cassettes/`.

**Make the gate block merges:** mark the `eval-smoke` check as required in branch protection.

**Trace store down:** spans are redacted and buffered to `<service>-spans-buffer.jsonl`, then flushed. **Redis down:** caches, budgets and rate limits are skipped.

**Delete a trace:** `DELETE /traces/{id}`. Retention: `SqlTraceStore.apply_retention`.

**Before production:** set `ADMIN_API_KEY`, replace the development app keys (`LLMLENS_KEY_<APP>`), set real prices with a date, and put authentication in front of the dashboard.

GitLab CI: not provided.
