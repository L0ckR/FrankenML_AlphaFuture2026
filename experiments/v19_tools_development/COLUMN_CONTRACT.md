# Exact parent edits and column-reference contract (isolated v19)

The candidate copy now rejects unknown explicitly requested columns instead of silently dropping an interaction or selector. The change is enabled by `FRANKEN_LLM_TOOLKIT=1`; `0` preserves the previous permissive behavior for the control arm. Root added trusted Engine → worker transport of this flag, rather than exposing the broader environment to workers.

The existing exact-parent override implementation already copies a verified successful parent's recipe and merges only explicit changes. The planner now recommends this path for follow-ups, with a target-transform-only example. A complete manually retyped recipe remains possible, but its column references are validated. The new test confirms that a `target_transform` override preserves the full parameter dictionary, numeric interactions, categorical crosses and exact generated code. List overrides replace the whole list; no implicit append or name correction occurs.

`frankenml_candidates.validate_feature_column_references(features, available_columns, scopes=...)` is a pure shared helper. Scopes are `selectors`, `fitted`, `interactions`, and `text`. It reports checked scope/reference counts, or raises a `ValueError` identifying the unknown explicit reference and its configuration path. Automatic interaction selection has no explicit column references and remains supported.

Stage placement matters:

1. The planner validates against raw `profile.columns` only when `n_features` proves that the supplied schema is complete, and the candidate has no generated-code or temporal-history transformation. Otherwise it records a deferred check. With fitted transforms it checks input selectors/sources immediately and defers interactions until fitted outputs exist.
2. `FeatureBuilder.fit` validates selection/drop/fitted source columns on the actual input frame after Engine generated-code execution and model-level temporal-history materialization.
3. It validates explicit numeric/categorical interaction references against retained input columns plus actual fitted outputs, before constant/type pruning. Consequently a valid constant column is not falsely classified as an unknown name.
4. `TextFrameBuilder.fit` checks explicit selectors and declared text columns on its actual input frame.

Selection happens before fitted transforms, so a fitted output cannot be selected as a raw source. It can be used by subsequent interactions. Generated-code and temporal outputs already exist at selection time and are allowed. The tests cover these distinctions. Unknown source names are never abbreviated, corrected, guessed from nearby names or evaluated against hidden data.

This contract checks existence and structural references. It deliberately does not reject a valid numeric/category mismatch using raw dtypes, because coercion and constant pruning may change eligibility. It cannot infer whether an existing but different column was accidentally substituted in a full recipe. Exact overrides avoid that retyping risk, and the measured effective diff exposes any actual configuration change.

Verification, with no live provider calls or benchmark model training:

- `test_column_contract_v19.py`: **10 passed** (0.152 s). Includes typo rejection in Planner, all explicit control categories, text selectors, generated/temporal/fitted stage cases, constant and automatic-feature compatibility, toolkit-off behavior, and primary/full-refit model paths. The estimator constructor is mocked; invalid columns are rejected before it is reached.
- Related fitted/text/history/effective-candidate/context/wire tests: **98 passed** (1.913 s).
- Real tiny pipeline `test_fitted_pipeline_v19.py`: **3 passed** (1.767 s, after importing all candidate test modules). Synthetic 60-row training, 18-row validation and 18-row inference frames exercise ExtraTrees regression/classification and LightGBM ranking, training-only fitted states, pickle reload, shard/permutation invariance and 78-row full refit. Two actual isolated workers confirm the trusted toolkit flag: the same unknown explicit interaction source succeeds with the legacy flag off and fails before fitting with it on. These are execution tests, with no external dataset or API. State equality across pickle reload checks every value/type/dtype/shape; each object's own pre/post inference bytes must remain unchanged. This avoids treating changed string-sharing pickle memo layout as a change in fitted values.
- Root's broader suite also exposed a minimal mocked review payload without optional containers. `bound_payload` now initializes absent containers and still recomputes facts only from delivered evidence. All **8** `test_review_scope_v18_rev3.py` cases pass (0.016 s); citation/coverage checks were not weakened.

Only `.local_setup/v19_candidate/` source and tests were modified. Production, frozen archives, benchmark inputs and frozen run results are unchanged. These checks demonstrate execution-contract correctness, not a new model score.
