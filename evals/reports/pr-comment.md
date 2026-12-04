<!-- llmlens-eval -->
### ✅ Eval gate: `docsqa` passed

dataset `861df9dd0fcf` · 80 examples · model `local/Qwen2.5-0.5B-Instruct-q4` · judge `none` · prompt `v1` · live LLM calls 0 · run cost at configured prices $0.0146

| Metric | n | Baseline | Candidate (CI) | Diff | CI of diff | Effect d | Result |
|---|---|---|---|---|---|---|---|
| token_f1 | 80 | 0.404 | 0.404 [0.310, 0.501] | +0.000 | [+0.000, +0.000] | 0.000 | pass |
| contains_gold | 80 | 0.362 | 0.362 [0.263, 0.475] | +0.000 | [+0.000, +0.000] | 0.000 | pass |
| retrieval_hit | 80 | 1.000 | 1.000 [1.000, 1.000] | +0.000 | [+0.000, +0.000] | 0.000 | pass |


<details><summary>Lowest-scoring examples</summary>

- `qa0000` score 0.00: 'Theatre'
- `qa0001` score 0.00: 'The Game'
- `qa0003` score 0.00: 'ribosomes'
- `qa0004` score 0.00: 'viniculture'
- `qa0008` score 0.00: '1/5'

</details>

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

### ✅ Eval gate: `summarizer` passed

dataset `eb32df87f242` · 20 examples · model `local/Qwen2.5-0.5B-Instruct-q4` · judge `none` · prompt `v1` · live LLM calls 0 · run cost at configured prices $0.0021

| Metric | n | Baseline | Candidate (CI) | Diff | CI of diff | Effect d | Result |
|---|---|---|---|---|---|---|---|
| rouge_l | 20 | 0.330 | 0.330 [0.280, 0.387] | +0.000 | [+0.000, +0.000] | 0.000 | pass |
| rouge1 | 20 | 0.409 | 0.409 [0.353, 0.467] | +0.000 | [+0.000, +0.000] | 0.000 | pass |
| length_ok | 20 | 1.000 | 1.000 [1.000, 1.000] | +0.000 | [+0.000, +0.000] | 0.000 | pass |


<details><summary>Lowest-scoring examples</summary>

- `sm0014` score 0.15: '#Person1# decided to buy a motorcycle.'
- `sm0012` score 0.17: '#Person1# decided to have a look at #Person2# and concluded that they were having a rash or allergy.'
- `sm0006` score 0.21: '#Person1# decided to buy a white cotton dress.'
- `sm0009` score 0.21: '#Person1# and #Person2# discuss the value of a book that was published in the past and is still in good condition.'
- `sm0007` score 0.23: "#Person1# asks about the country's exports and imports. #Person2# shares their country's exports and imports, including coal, copper, and oil. #Person1# inquire"

</details>
