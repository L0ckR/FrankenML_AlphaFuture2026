# Numeric typing fix after the rev2 stop

The root agent confirmed the rev2 suite stopped before this patch. Historical ZIPs, manifests, receipts and the root-cause evidence remain unchanged. No outer labels or API were used.

`frankenml_models.py` now casts clamped float-only values back to float. ExtraTrees count/fraction parameters choose their branch by numeric type: integer `1` remains one item, float `1.0` remains the entire fraction where sklearn permits it. HistGradientBoosting uses float-only `max_features` and integer-only leaf counts. Ambiguous strings, booleans, invalid fractions and nonfinite values are rejected before model execution. Existing count caps and the leaf-fraction cap remain; the valid split-fraction endpoint `1.0` is supported. Invalid float leaf fraction `1.0` is rejected, rather than silently reinterpreted as count one.

`frankenml_candidates.py` preserves ExtraTrees count/fraction types in semantic identity and reports type-only changes in effective diffs. Other numeric aliases remain equivalent when the executor really coerces them to the same type; inactive bootstrap sampling controls are still ignored. `frankenml_llm_vocabulary.py` describes these typed semantics, with schema version 6.

Validation: **59 tests passed** — 14 new focused numeric tests, 13 existing effective-candidate tests, and 32 existing runtime/vocabulary/refit/coder/search tests. New tests include `_validate_params`, JSON round trips, typed idempotence, equality of worker and visible parameters, distinct semantic IDs and queue deduplication. Six tiny synthetic sklearn fits check the real execution path: HGB classifier/regressor accept full-feature fraction `1.0`; ExtraTrees classifier/regressor actually use one versus six features for integer `1` versus float `1.0`. Each uses one thread and at most 32 rows / 6 features. No real benchmark fit was restarted by this work.

Commands:

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python -m unittest discover -s tests -p test_runtime_numeric_types_v18.py -v
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python -m unittest discover -s tests -p test_effective_candidates_v15.py -v
```

The additional 32 tests combined discovery patterns `test_runtime_v8.py`, `test_llm_vocabulary_v9.py`, `test_refit_v9.py`, `test_coder_semantics_v15.py` and `test_search_expansion_v18.py` in one unittest suite. `git diff --check` passed. [fix_verification.json](fix_verification.json) records the source/test hashes at completion.

The defect existed in v7 as well as v17/rev2. The patch corrects a measured local execution error and silent count/fraction changes; its effect on benchmark quality and the cause of the historical Boosters zero remain unmeasured.
