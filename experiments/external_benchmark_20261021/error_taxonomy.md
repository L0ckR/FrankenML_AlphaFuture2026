# External benchmark evidence taxonomy

Saved runtime/evaluator evidence only; no targets or model predictions loaded; no training

Counts describe evidence items, not independent incidents or proven root causes.

## Observed initiating failures

| Case | Initiating failure | Source location | Evidence |
|---|---|---|---|
| annthyroid | The declared unsupervised task has no target; the loader requires a supervised target | frankenml_data.py:197 | /home/lockr/projects/FrankenML_AlphaFuture2026/experiments/external_benchmark_20261021/evidence/annthyroid/launch_tail.log |
| ranking | The loader explicitly rejects the declared primary metric | frankenml_data.py:141 | /home/lockr/projects/FrankenML_AlphaFuture2026/experiments/external_benchmark_20261021/evidence/ranking/launch_tail.log |
| wholesale | The declared unsupervised task has no target; the loader requires a supervised target | frankenml_data.py:197 | /home/lockr/projects/FrankenML_AlphaFuture2026/experiments/external_benchmark_20261021/evidence/wholesale/launch_tail.log |

Missing submission CSVs and absent report/provenance checks following these loader failures are downstream symptoms.

| Case | Category | Kind | Observation | Evidence |
|---|---|---|---|---|
| adult | validation_strategy | observation | Recorded external validation strategy | /home/lockr/projects/FrankenML_AlphaFuture2026/experiments/external_benchmark_20261021/evidence/adult/evaluator_result.json/metadata/split |
| adult | validation_strategy | observation | Recorded internal validation strategy | /home/lockr/projects/FrankenML_AlphaFuture2026/experiments/external_benchmark_20261021/evidence/adult/report.json/split |
| adult | llm_scope | limitation | No configured LLM response was evaluated; results cover built-in search only | /home/lockr/projects/FrankenML_AlphaFuture2026/experiments/external_benchmark_20261021/evidence/adult/report.json/llm_usage |
| ames | validation_strategy | observation | Recorded external validation strategy | /home/lockr/projects/FrankenML_AlphaFuture2026/experiments/external_benchmark_20261021/evidence/ames/evaluator_result.json/metadata/split |
| ames | validation_strategy | observation | Recorded internal validation strategy | /home/lockr/projects/FrankenML_AlphaFuture2026/experiments/external_benchmark_20261021/evidence/ames/report.json/split |
| ames | llm_scope | limitation | No configured LLM response was evaluated; results cover built-in search only | /home/lockr/projects/FrankenML_AlphaFuture2026/experiments/external_benchmark_20261021/evidence/ames/report.json/llm_usage |
| annthyroid | unknown | confirmed_failure | Evaluator check returned false: exit_zero (downstream_symptom) | /home/lockr/projects/FrankenML_AlphaFuture2026/experiments/external_benchmark_20261021/evidence/annthyroid/evaluator_result.json/checks/exit_zero |
| annthyroid | refit_provenance | confirmed_failure | Evaluator check returned false: submission_verified (downstream_symptom) | /home/lockr/projects/FrankenML_AlphaFuture2026/experiments/external_benchmark_20261021/evidence/annthyroid/evaluator_result.json/checks/submission_verified |
| annthyroid | refit_provenance | risk | Evaluator check returned false: full_refit_complete | /home/lockr/projects/FrankenML_AlphaFuture2026/experiments/external_benchmark_20261021/evidence/annthyroid/evaluator_result.json/checks/full_refit_complete |
| annthyroid | parser_load | confirmed_failure | Evaluator check returned false: requested_task_type_matches (downstream_symptom) | /home/lockr/projects/FrankenML_AlphaFuture2026/experiments/external_benchmark_20261021/evidence/annthyroid/evaluator_result.json/checks/requested_task_type_matches |
| annthyroid | parser_load | confirmed_failure | Evaluator check returned false: requested_metric_matches (downstream_symptom) | /home/lockr/projects/FrankenML_AlphaFuture2026/experiments/external_benchmark_20261021/evidence/annthyroid/evaluator_result.json/checks/requested_metric_matches |
| annthyroid | schema_probability | confirmed_failure | Evaluator check returned false: predictions_and_metric_valid (downstream_symptom) | /home/lockr/projects/FrankenML_AlphaFuture2026/experiments/external_benchmark_20261021/evidence/annthyroid/evaluator_result.json/checks/predictions_and_metric_valid |
| annthyroid | validation_strategy | observation | Recorded external validation strategy | /home/lockr/projects/FrankenML_AlphaFuture2026/experiments/external_benchmark_20261021/evidence/annthyroid/evaluator_result.json/metadata/split |
| annthyroid | unknown | confirmed_failure | Evaluator recorded an error (downstream_symptom) | /home/lockr/projects/FrankenML_AlphaFuture2026/experiments/external_benchmark_20261021/evidence/annthyroid/evaluator_result.json/evaluation_error |
| annthyroid | llm_scope | limitation | Evaluator explicitly disabled LLM; provider/model-planning quality was not tested | /home/lockr/projects/FrankenML_AlphaFuture2026/experiments/external_benchmark_20261021/evidence/annthyroid/evaluator_result.json/llm_mode |
| annthyroid | unknown | confirmed_failure | Runtime recorded a non-success status (downstream_symptom) | /home/lockr/projects/FrankenML_AlphaFuture2026/experiments/external_benchmark_20261021/evidence/annthyroid/runtime.json |
| annthyroid | refit_provenance | risk | Final output did not complete every selected full-data refit | /home/lockr/projects/FrankenML_AlphaFuture2026/experiments/external_benchmark_20261021/evidence/annthyroid/runtime.json/submission_provenance |
| annthyroid | refit_provenance | confirmed_failure | Submission provenance verification returned false (downstream_symptom) | /home/lockr/projects/FrankenML_AlphaFuture2026/experiments/external_benchmark_20261021/evidence/annthyroid/runtime.json/submission_provenance |
| annthyroid | parser_load | confirmed_failure | Failed process emitted exception traceback (primary_evidence) | /home/lockr/projects/FrankenML_AlphaFuture2026/experiments/external_benchmark_20261021/evidence/annthyroid/launch_tail.log |
| bike | validation_strategy | observation | Recorded external validation strategy | /home/lockr/projects/FrankenML_AlphaFuture2026/experiments/external_benchmark_20261021/evidence/bike/evaluator_result.json/metadata/split |
| bike | schema_probability | confirmed_failure | Recorded trial failure | /home/lockr/projects/FrankenML_AlphaFuture2026/experiments/external_benchmark_20261021/evidence/bike/20261021T123235_0342f47e129e435ba44b751b740d5343/trials.json/4 |
| bike | validation_strategy | observation | Recorded internal validation strategy | /home/lockr/projects/FrankenML_AlphaFuture2026/experiments/external_benchmark_20261021/evidence/bike/report.json/split |
| bike | llm_scope | limitation | No configured LLM response was evaluated; results cover built-in search only | /home/lockr/projects/FrankenML_AlphaFuture2026/experiments/external_benchmark_20261021/evidence/bike/report.json/llm_usage |
| clothing_text | validation_strategy | observation | Recorded external validation strategy | /home/lockr/projects/FrankenML_AlphaFuture2026/experiments/external_benchmark_20261021/evidence/clothing_text/evaluator_result.json/metadata/split |
| clothing_text | validation_strategy | observation | Recorded internal validation strategy | /home/lockr/projects/FrankenML_AlphaFuture2026/experiments/external_benchmark_20261021/evidence/clothing_text/report.json/split |
| clothing_text | llm_scope | limitation | No configured LLM response was evaluated; results cover built-in search only | /home/lockr/projects/FrankenML_AlphaFuture2026/experiments/external_benchmark_20261021/evidence/clothing_text/report.json/llm_usage |
| covertype | validation_strategy | observation | Recorded external validation strategy | /home/lockr/projects/FrankenML_AlphaFuture2026/experiments/external_benchmark_20261021/evidence/covertype/evaluator_result.json/metadata/split |
| covertype | validation_strategy | observation | Recorded internal validation strategy | /home/lockr/projects/FrankenML_AlphaFuture2026/experiments/external_benchmark_20261021/evidence/covertype/report.json/split |
| covertype | llm_scope | limitation | No configured LLM response was evaluated; results cover built-in search only | /home/lockr/projects/FrankenML_AlphaFuture2026/experiments/external_benchmark_20261021/evidence/covertype/report.json/llm_usage |
| ranking | unknown | confirmed_failure | Evaluator check returned false: exit_zero (downstream_symptom) | /home/lockr/projects/FrankenML_AlphaFuture2026/experiments/external_benchmark_20261021/evidence/ranking/evaluator_result.json/checks/exit_zero |
| ranking | refit_provenance | confirmed_failure | Evaluator check returned false: submission_verified (downstream_symptom) | /home/lockr/projects/FrankenML_AlphaFuture2026/experiments/external_benchmark_20261021/evidence/ranking/evaluator_result.json/checks/submission_verified |
| ranking | refit_provenance | risk | Evaluator check returned false: full_refit_complete | /home/lockr/projects/FrankenML_AlphaFuture2026/experiments/external_benchmark_20261021/evidence/ranking/evaluator_result.json/checks/full_refit_complete |
| ranking | parser_load | confirmed_failure | Evaluator check returned false: requested_task_type_matches (downstream_symptom) | /home/lockr/projects/FrankenML_AlphaFuture2026/experiments/external_benchmark_20261021/evidence/ranking/evaluator_result.json/checks/requested_task_type_matches |
| ranking | parser_load | confirmed_failure | Evaluator check returned false: requested_metric_matches (downstream_symptom) | /home/lockr/projects/FrankenML_AlphaFuture2026/experiments/external_benchmark_20261021/evidence/ranking/evaluator_result.json/checks/requested_metric_matches |
| ranking | schema_probability | confirmed_failure | Evaluator check returned false: predictions_and_metric_valid (downstream_symptom) | /home/lockr/projects/FrankenML_AlphaFuture2026/experiments/external_benchmark_20261021/evidence/ranking/evaluator_result.json/checks/predictions_and_metric_valid |
| ranking | validation_strategy | observation | Recorded external validation strategy | /home/lockr/projects/FrankenML_AlphaFuture2026/experiments/external_benchmark_20261021/evidence/ranking/evaluator_result.json/metadata/split |
| ranking | unknown | confirmed_failure | Evaluator recorded an error (downstream_symptom) | /home/lockr/projects/FrankenML_AlphaFuture2026/experiments/external_benchmark_20261021/evidence/ranking/evaluator_result.json/evaluation_error |
| ranking | llm_scope | limitation | Evaluator explicitly disabled LLM; provider/model-planning quality was not tested | /home/lockr/projects/FrankenML_AlphaFuture2026/experiments/external_benchmark_20261021/evidence/ranking/evaluator_result.json/llm_mode |
| ranking | unknown | confirmed_failure | Runtime recorded a non-success status (downstream_symptom) | /home/lockr/projects/FrankenML_AlphaFuture2026/experiments/external_benchmark_20261021/evidence/ranking/runtime.json |
| ranking | refit_provenance | risk | Final output did not complete every selected full-data refit | /home/lockr/projects/FrankenML_AlphaFuture2026/experiments/external_benchmark_20261021/evidence/ranking/runtime.json/submission_provenance |
| ranking | refit_provenance | confirmed_failure | Submission provenance verification returned false (downstream_symptom) | /home/lockr/projects/FrankenML_AlphaFuture2026/experiments/external_benchmark_20261021/evidence/ranking/runtime.json/submission_provenance |
| ranking | parser_load | confirmed_failure | Failed process emitted exception traceback (primary_evidence) | /home/lockr/projects/FrankenML_AlphaFuture2026/experiments/external_benchmark_20261021/evidence/ranking/launch_tail.log |
| wholesale | unknown | confirmed_failure | Evaluator check returned false: exit_zero (downstream_symptom) | /home/lockr/projects/FrankenML_AlphaFuture2026/experiments/external_benchmark_20261021/evidence/wholesale/evaluator_result.json/checks/exit_zero |
| wholesale | refit_provenance | confirmed_failure | Evaluator check returned false: submission_verified (downstream_symptom) | /home/lockr/projects/FrankenML_AlphaFuture2026/experiments/external_benchmark_20261021/evidence/wholesale/evaluator_result.json/checks/submission_verified |
| wholesale | refit_provenance | risk | Evaluator check returned false: full_refit_complete | /home/lockr/projects/FrankenML_AlphaFuture2026/experiments/external_benchmark_20261021/evidence/wholesale/evaluator_result.json/checks/full_refit_complete |
| wholesale | parser_load | confirmed_failure | Evaluator check returned false: requested_task_type_matches (downstream_symptom) | /home/lockr/projects/FrankenML_AlphaFuture2026/experiments/external_benchmark_20261021/evidence/wholesale/evaluator_result.json/checks/requested_task_type_matches |
| wholesale | parser_load | confirmed_failure | Evaluator check returned false: requested_metric_matches (downstream_symptom) | /home/lockr/projects/FrankenML_AlphaFuture2026/experiments/external_benchmark_20261021/evidence/wholesale/evaluator_result.json/checks/requested_metric_matches |
| wholesale | schema_probability | confirmed_failure | Evaluator check returned false: predictions_and_metric_valid (downstream_symptom) | /home/lockr/projects/FrankenML_AlphaFuture2026/experiments/external_benchmark_20261021/evidence/wholesale/evaluator_result.json/checks/predictions_and_metric_valid |
| wholesale | validation_strategy | observation | Recorded external validation strategy | /home/lockr/projects/FrankenML_AlphaFuture2026/experiments/external_benchmark_20261021/evidence/wholesale/evaluator_result.json/metadata/split |
| wholesale | unknown | confirmed_failure | Evaluator recorded an error (downstream_symptom) | /home/lockr/projects/FrankenML_AlphaFuture2026/experiments/external_benchmark_20261021/evidence/wholesale/evaluator_result.json/evaluation_error |
| wholesale | llm_scope | limitation | Evaluator explicitly disabled LLM; provider/model-planning quality was not tested | /home/lockr/projects/FrankenML_AlphaFuture2026/experiments/external_benchmark_20261021/evidence/wholesale/evaluator_result.json/llm_mode |
| wholesale | unknown | confirmed_failure | Runtime recorded a non-success status (downstream_symptom) | /home/lockr/projects/FrankenML_AlphaFuture2026/experiments/external_benchmark_20261021/evidence/wholesale/runtime.json |
| wholesale | refit_provenance | risk | Final output did not complete every selected full-data refit | /home/lockr/projects/FrankenML_AlphaFuture2026/experiments/external_benchmark_20261021/evidence/wholesale/runtime.json/submission_provenance |
| wholesale | refit_provenance | confirmed_failure | Submission provenance verification returned false (downstream_symptom) | /home/lockr/projects/FrankenML_AlphaFuture2026/experiments/external_benchmark_20261021/evidence/wholesale/runtime.json/submission_provenance |
| wholesale | parser_load | confirmed_failure | Failed process emitted exception traceback (primary_evidence) | /home/lockr/projects/FrankenML_AlphaFuture2026/experiments/external_benchmark_20261021/evidence/wholesale/launch_tail.log |

- A finding is an evidence item, not a unique root cause; one incident can have multiple evidence items.
- Risks, observations, limitations and unreadable evidence are not counted as confirmed failures.
- Exit code -9 alone does not establish out-of-memory; missing files do not establish model failure.
- Offline runs cannot establish LLM planning, generated-feature, or provider integration quality.
- Internal validation scores are not external benchmark scores or a Boosters score.
