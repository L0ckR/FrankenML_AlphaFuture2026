# Regression block reproduction

This is a finite manual CPU study adapter, not a release candidate or a claim of RMSE <= 30. The shared controller supplies data, exact temporal splits, worker isolation, wall limits, selection and receipts. No task fits start at import. The adapter never opens task data, query labels or network connections.

`initial_candidates()` yields 15 recipes, interleaved by block across XGBoost, LightGBM and CatBoost. Five blocks are history/direct target, history/residual target, residual plus learned input imputation, residual plus correlated-group PCA, and residual plus both blocks. Hyperparameters, training features and raw-scale RMSE are matched within each family. Categorical target means and arbitrary task-specific row filters are excluded. `study_recipe_groups()` exposes the exact comparisons and budgets; adaptive `suggest_candidate()` is deliberately disabled.

`fit_predict(X_fit, y_fit, X_stop, y_stop, X_query, *, recipe, seed, threads, max_seconds, refit, task_metadata)` returns `valid_pred`, `test_pred`, `best_iteration`, and JSON-safe `metadata`. Query may be one DataFrame or a dictionary of DataFrames. Each physical call is CPU-only, one to eight threads; primary and earlier-window fits allow at most 240 seconds, while a full-data refit allows up to 1200 seconds from the caller's remaining study reserve. All caps include preprocessing and prediction. The caller still needs an OS watchdog and RSS limit because individual preprocessing operations cannot be interrupted safely. Stop rows must strictly follow fit rows. History requires an explicit time role and available supplied or fit-only discovered entity keys; no silent raw-feature fallback exists. An unavailable PCA or imputation block fails explicitly rather than being reported as an executed ablation.

Call `lock_recipe_for_refit(recipe, result)` on the selected successful result. It binds its source recipe, learned iteration count and discovered history configuration. Full-data preprocessing statistics are refitted, but role/key definitions and learner iteration contract remain fixed. Pass `X_stop=None, y_stop=None, refit=True`. A refit that exhausts its deadline or misses its frozen count is rejected; LightGBM's explicitly recorded natural convergence is permitted without inventing extra trees.

`select_block_pairs(records)` accepts `{trial_id: {recipe, score, status?}}` and returns at most two deterministic positive matched pairs, one for PCA-only and one for imputation-only. Each returned item has `baseline_id`, `candidate_id`, `primary_gain`, `block`, and `family`. Different hyperparameters, combined transforms, failed records and nonfinite scores cannot qualify. The controller locks this selection before one earlier temporal window. Shared baselines may be cached only with identical physical execution identity. A combined recipe or final blend does **not** inherit either single-block result.

Budget suggestion: 15 primary ceilings of 240 seconds (3600 total maximum); at most four physical earlier-window fits (960 maximum); preserve 1200 seconds for at most three complete refits plus output, allocating that shared reserve by measured source cost. All work shares the two-hour ceiling. A truncated comparison stays unavailable; no retries or alternate-window search. Existing outer diagnostics are excluded from study selection.

Run only the tiny synthetic tests with:

```bash
/home/lockr/.cache/frankenml_v29_validation_runtime_20261023/bin/python experiments/v34_source_research_20261024/code/regression/test_research.py -v
```

The module search path must contain the sealed V33 source directory. `source_to_local_audit.json` records local source evidence, excluded leakage and implementation differences. No notebook code is copied; no original competition score is claimed to have been reproduced.
