# V21 experimental agent tools

This work is isolated on `feature/agent-cleaning-cv-models`. The running V20 comparison, its archive and its inputs are unchanged. V21 is an experimental build, not a demonstrated replacement for the best previous submission. No hackathon or new outer score is claimed.

## Implemented production paths

- Optional `FRANKEN_POLICY=optuna`: Optuna 4.2.1 ask/tell proposes parameter changes after initial affordable portfolio coverage. The existing model worker owns training and the same time/trial budget. The default remains `portfolio`. Each study holds representation, code, cleaning, objective, untouched parameters and primary split fixed. A short study can remain random startup; diagnostics identify this. This is an automatic parameter proposer, not an LLM tool call or evidence of LLM reasoning.
- Candidate-level `cleaning`: IQR, MAD or IsolationForest fitted on training predictors only; drop or downweight at most 10%. Training labels only veto unsafe class removal. Detection runs separately within each fold/refit; validation and test rows are unchanged. Unknown/inactive controls fail validation. Unusual rows are not presumed incorrect. Reports distinguish input rows, retained rows, affected rows, actual detector fit calls and guard fallbacks.
- `gaussian_nb`, `linear_svm`, `knn`: trained preprocessing, bounded matrix sizes, sample weights, global class alignment, serialization and final fitting. GaussianNB/SVM classification support native/OvR/OvO, with finite class/pair caps and actual base-fit accounting. SVM and pairwise aggregate scores are uncalibrated. GaussianNB is unavailable for regression; regression has no multiclass decomposition.
- Paired validation actions accept explicit `folds=2..4`. IID/grouped data use one complete partition; time data retain earlier-to-later windows. Incomplete requests cannot confirm a recipe. These are adaptive diagnostics within primary training data, not an untouched test or OOF feature-generation API. Four paired folds can consume the entire default eight-secondary-fit allowance.
- LLM context retains exact cleaning recipes, compact numerical cleaning evidence, parent/child deltas and general research procedures. Invalid task/model combinations and invalid classical parameters reject the individual proposal rather than the whole response. An already materialized feature request remains eligible for Optuna without repeating code generation.

An engine trial, a detector fit and an OvR/OvO base fit are different units. Nested work consumes the enclosing trial deadline and is reported in metadata; the primary/secondary trial counters are not claims about the exact number of estimator `.fit` calls.

## External comparisons

`scripts/benchmark_v21_automl.py` is a separate benchmark adapter for pinned FLAML and a restricted official-core LightAutoML pipeline. It is not included as a callable backend in the submitted agent. Their integration/API constraints and primary-source research are documented in [AutoML research](V21_AUTOML_RESEARCH.md). No extra dependency was added to `requirements.txt` or installed into the shared running V20 environment.

The prepared cases and confirmation limitations are in [comparison protocol](V21_COMPARISON_PROTOCOL.md). Four larger locally unused cases were subsequently selected before any quality evaluation: Banknote Authentication, Waveform v1, Electrical Grid Stability regression and Naval Compressor regression. Their [source selection and limitations](../experiments/v21_confirmation_holdout/SOURCE_SELECTION.md) include simulation provenance and the Naval archive's license discrepancy. All four have eligible confirmation reserves; the original four small cases are retained. The comparison remains unfrozen and unexecuted. Successful imports, synthetic model checks, a valid ZIP and equal constructor splits do not establish better predictive quality.

## Verification artifacts

- `experiments/v21_release/flat_verification.json`: exact experimental ZIP SHA, root-only layout, CRC, fresh-process imports and unchanged original requirements SHA.
- `experiments/v21_release/engine_preflight_verified.json`: sixteen constructors on the initial four tasks, two seeds and LLM off/on, without model fits, API calls or evaluator-array reads. All individual checks pass. It separately records three tasks without an eligible independent confirmation reserve.
- `experiments/v21_confirmation_holdout/engine_preflight_verified.json`: sixteen constructors on the four larger cases, using the same final archive; all pass and have eligible confirmation reserves.
- `experiments/v21_release/verification.json`: **936 tests pass**, including a real synthetic ordinary-worker ask/tell/refit path. An integration failure caused by expanded skill instructions displacing fresh rejection feedback was found and fixed; 63 focused context checks then passed before the final full suite.
- `experiments/v21_release/automl_smoke.json`: all six synthetic adapter attempts retained, including two development failures and four subsequent successes; no real dataset quality measurements.
- `experiments/v21_release/engine_preflight.json`: retained initial checker output. Its individual checks also pass, but the old seven-case total check was inapplicable to four tasks; the rerun fixes that aggregate checker only.

The ZIP is `submissions/frankenml_solution_v21_experimental_flat.zip`, SHA256 `ace719930d41cdb4729b7ea9ce6a2b42b605fc27fce083eea95525cacf3a3736`. It keeps the ordinary default policy; opt-in Optuna is a runtime configuration. It has not been submitted to Boosters.
