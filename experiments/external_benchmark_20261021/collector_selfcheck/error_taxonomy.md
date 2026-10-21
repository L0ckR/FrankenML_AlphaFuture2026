# External benchmark evidence taxonomy

Saved runtime/evaluator evidence only; no targets or model predictions loaded; no training

Counts describe evidence items, not independent incidents or proven root causes.

| Case | Category | Kind | Observation | Evidence |
|---|---|---|---|---|
| classification | validation_strategy | observation | Recorded external validation strategy | /home/lockr/projects/FrankenML_AlphaFuture2026/experiments/local_v10/benchmarks/v10_final/classification/result.json/split |
| classification | timeout_memory | confirmed_failure | Recorded trial failure | /home/lockr/projects/FrankenML_AlphaFuture2026/experiments/local_v10/benchmarks/v10_final/classification/task/frankenml_runs/20261021T120325_00ae756f73d44353b238dd891f6a959e/trials.json/10 |
| classification | validation_strategy | observation | Recorded internal validation strategy | /home/lockr/projects/FrankenML_AlphaFuture2026/experiments/local_v10/benchmarks/v10_final/classification/task/frankenml_report.json/split |
| classification | llm_scope | limitation | No configured LLM response was evaluated; results cover built-in search only | /home/lockr/projects/FrankenML_AlphaFuture2026/experiments/local_v10/benchmarks/v10_final/classification/task/frankenml_report.json/llm_usage |

- A finding is an evidence item, not a unique root cause; one incident can have multiple evidence items.
- Risks, observations, limitations and unreadable evidence are not counted as confirmed failures.
- Exit code -9 alone does not establish out-of-memory; missing files do not establish model failure.
- Offline runs cannot establish LLM planning, generated-feature, or provider integration quality.
- Internal validation scores are not external benchmark scores or a Boosters score.
