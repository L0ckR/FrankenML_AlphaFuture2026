# Runtime numeric typing: read-only root-cause audit

The failed rev2 trial `t013_71ac06fd` requested `histgb.max_features=1.0` (float). Its worker request still contains that float, while the recorded effective configuration contains integer `1`. sklearn 1.5.2 rejects the latter before training: HistGradientBoosting `max_features` requires a float in `(0, 1]`. `training_completed=false`; no quality was measured for this trial.

The cause is in `frankenml_models._bounded_number`, not the semantic fingerprint. The helper first casts to float, then calls `min(upper, max(lower, result))`. The `max_features` branch passes integer upper bound `1`. At equality, Python `min` returns its first argument, the integer bound. The noninteger return branch does not cast the clamped value back to float. `Engine.run_trial` sends the original candidate to the worker; the worker independently calls `_clean_parameters`, which repeats the same conversion. `effective_config` also calls that normalizer, so it correctly records the already-wrong execution type.

The same bug is present in exact v7, v17 and rev2 archives. `_bounded_number` source SHA256 is identical in all three: `dcec21719bb00fb285d5c32d9e049e1784104f3f37ca52792db29813b98340e6`. The AST bodies of the `max_features`, `max_samples` and `min_samples_*` branches also match across all three. v17 and rev2 `_clean_parameters` are byte-identical. This is an inherited defect, not evidence of a newly introduced v17 cause of the historical Boosters zero.

| Requested parameter | Normalized runtime value | Constructor-only finding |
| --- | --- | --- |
| HistGradientBoosting classifier/regressor `max_features=1.0` | integer `1` | Valid request becomes `InvalidParameterError` |
| HistGradientBoosting `max_features=0.85` | float `0.85` | Valid before and after |
| ExtraTrees classifier/regressor `max_features=1.0` | integer `1` | Both validate, but all features become one feature per split |
| ExtraTrees `max_samples=1.0`, `bootstrap=True` | integer `1` | Both validate; sklearn's bootstrap helper returns 100 versus 1 draw for 100 input rows |
| ExtraTrees `min_samples_split=1.0` | integer `2` | Both validate; fraction of all rows becomes a two-row minimum |
| ExtraTrees `max_features=1` or `max_samples=1` | integer `1` | Integer count remains a count; a blanket conversion to float would introduce a new semantic regression |
| ExtraTrees `min_samples_leaf=1.0` | integer `1` | Requested float is already invalid in sklearn 1.5.2; do not describe this as a valid-request regression |

The ExtraTrees behavior follows sklearn's integer-versus-fraction branches in `tree/_classes.py` (`BaseDecisionTree._fit`, lines 327–346). That function was only inspected, never called. Its source SHA256 is `b9ccfe84c95cf3ef1c42075d1db91a6761f59c198f9e116b4c30de5d45092b93`. The bootstrap helper was called with scalar counts only, without data or fitting.

The float-bound scan also finds 41 endpoint type drifts per archive across CatBoost, LightGBM, XGBoost, linear models and HistGradientBoosting: regularizers, sampling fractions and `l1_ratio` can become integers at integer-valued bounds. These observations prove type drift only. They do not establish failures in every affected library; most such parameters represent ordinary real numbers rather than count/fraction unions. Special-model `_number` returns its explicitly cast float without this clamp and does not have this particular endpoint defect.

Proposed general correction, after the current run is explicitly stopped:

1. Make `_bounded_number(..., integer=False)` always return `float(result)` after clamping; count-only branches must still return integers.
2. Resolve runtime parameters by family and declared parameter type. HistGradientBoosting `max_features` is fraction-only. ExtraTrees `max_features`, `max_samples` and `min_samples_split` distinguish integer counts from float fractions; preserve that distinction before choosing bounds. A blanket float cast in their current value-based branches is insufficient. Reject or explicitly report unsupported fraction/count inputs instead of silently interpreting one as the other.
3. Keep runtime resolution, evidence display and execution aligned. The worker and effective configuration should use the same typed resolver, with no fingerprint payload passed back into execution.
4. Update semantic identity alongside the resolver. `frankenml_candidates._number` currently collapses integral floats to integers for hash payloads, and `effective_diff` uses Python numeric equality, where `1 == 1.0`. Once valid union types are preserved, those operations would incorrectly merge distinct ExtraTrees recipes. Hash the typed effective representation, or tag count/fraction meanings explicitly; allow numeric equivalence only where the executor itself coerces both requests to the same typed value. This change belongs to the candidates/identity owner.
5. Add data-free contract tests for both classification and regression constructors: strict HGB endpoint acceptance; ExtraTrees count/fraction preservation and distinct identities; fixed-float regularizer endpoints; count-only parameters; idempotent normalization; and equivalence between displayed effective parameters and worker normalization. Retain the existing clamp/resource bounds where they do not contradict the declared parameter semantics.

Evidence: [evidence.json](evidence.json), SHA256 `8c6bd88f2c16f37da71174890ac33bea9b171fd7124d24d37cb7d6af7381d834`; [reproduce.py](reproduce.py), SHA256 `57202caec4e6f9584ca33a7edd401db3d7346d2b52e5436f9aadb1a843e04e3f`. The script checks exact ZIP hashes, executes only `_ALLOWED`, `_bounded_number` and `_clean_parameters` extracted through AST, and runs 54 constructor validations. All estimator `fit` methods are replaced with a function that raises if called. Six probes reproduce valid HGB inputs becoming invalid (two task types × three releases). Source function/member hashes and the failed trial's immutable JSON artifact hashes are included.

No production or frozen source was changed. No model fitting, API request, raw prompt, dataset CSV, prediction, NPZ or evaluator array was used by this audit. No historical platform score is inferred from it.
