### ✅ Eval gate: `tickettriage` passed

dataset `cbc517e6284e` · 75 examples · model `local/Qwen2.5-0.5B-Instruct-q4` · judge `none` · prompt `v1` · live LLM calls 0 · run cost at configured prices $0.0072

| Metric | n | Baseline | Candidate (CI) | Diff | CI of diff | Effect d | Result |
|---|---|---|---|---|---|---|---|
| field_f1 | 75 | 0.493 | 0.493 [0.437, 0.550] | +0.000 | [+0.000, +0.000] | 0.000 | pass |
| category_acc | 75 | 0.533 | 0.533 [0.427, 0.640] | +0.000 | [+0.000, +0.000] | 0.000 | pass |
| priority_acc | 75 | 0.360 | 0.360 [0.253, 0.467] | +0.000 | [+0.000, +0.000] | 0.000 | pass |
| triage_schema | 75 | 1.000 | 1.000 [1.000, 1.000] | +0.000 | [+0.000, +0.000] | 0.000 | pass |


<details><summary>Lowest-scoring examples</summary>

- `tt0003` score 0.00: '{\n  "category": "technical",\n  "priority": "medium",\n  "order_id": null,\n  "product": null\n}'
- `tt0007` score 0.00: '{\n  "category": "technical",\n  "priority": "high",\n  "order_id": null,\n  "product": null\n}'
- `tt0018` score 0.00: '{\n  "category": "technical",\n  "priority": "high",\n  "order_id": null,\n  "product": null\n}'
- `tt0042` score 0.00: '{\n  "category": "technical",\n  "priority": "high",\n  "order_id": null,\n  "product": null\n}'
- `tt0051` score 0.00: '{\n  "category": "technical",\n  "priority": "medium",\n  "order_id": null,\n  "product": null\n}'

</details>
