# V21 bounded AutoML controls

`scripts/benchmark_v21_automl.py` prepares reproducible external controls using
**FLAML 2.3.6** and **LightAutoML 0.4.2**. These are experimental benchmark
dependencies in `.local_setup/v21_deps`, not production dependencies or a change
to `requirements.txt`. No V21 real-data quality results have been measured by
this adapter. Successful synthetic smoke tests establish operability only.

## Fixed comparison contract

Both backends receive the same explicitly serialized primary training and
validation positions. The benchmark coordinator must produce this artifact
using the agent's trusted train-side preparation, including its prospective
confirmation reservation, **before** any model results. The adapter never calls
`make_split`, selects a seed, or accepts evaluator/outer-label arrays.

The split is JSON schema version 1 with `train_indices`, `valid_indices`,
`confirmation_indices`, `excluded_indices`, and `source_train_sha256`.
Optional fields are `seed` and `description`. Positions must be disjoint and
account for every row in the source training file. Declared groups cannot cross
the first three partitions; a declared time column requires strict
`train < validation < confirmation` chronology. Missing classes in the fixed
classification training partition cause a retained failure, not a new split.

Search sees only primary training/validation rows. FLAML's final locked refit
uses **all supplied training-file rows**, including reserved and previously
purged rows, matching a final full-data training contract. Confirmation rows
never enter its search. LightAutoML retains the validation-trained models and
does not consume those extra labels. This difference must accompany any later
outer comparison; their final training sets are not equal.

ID and group columns are excluded using the data dictionary and metadata.
Text remains available as categorical values; this restricted control does not
claim to be an NLP or pretrained-text baseline. Numeric labels and features
come from the prepared inputs without dataset-specific transformations.

The metrics are original-scale RMSE (lower is better) and MacroF1 (higher is
better), with all declared classes included even if absent from validation.
Classification predictions use declared class order; LightAutoML probabilities
are thresholded at 0.5 for binary tasks and argmaxed for multiclass tasks.
Unknown class remapping is rejected. Inner metrics are not outer quality.

## Backend assemblies and limitations

FLAML searches an explicit subset of `lgbm`, `xgboost`, `rf`, `extra_tree`,
`catboost`, with exact `X_val/y_val`, one holdout fold, no sample-size search,
rare-class augmentation, ensembles, Ray or Spark. Its custom objective is RMSE
or `1 - MacroF1`. Search receives 65% of the remaining shared time. The selected
log record must match estimator, configuration and loss exactly. A new AutoML
object uses `retrain_from_log(train_full=True, record_id=...)`; a read-only
observer at the version-pinned training entry point verifies one completed fit
on every supplied training row and exactly the selected sanitized configuration.

FLAML 2.3.6 still constructs an administrative split inside this refit API,
despite `train_full=True`. `split_type='uniform'` avoids a tiny-class stratified
split failure. That partition is never scored or used to select a model; the
observed actual refit uses all rows. `record_id` bypasses the library's own time
budget, so the supervisor deadline remains authoritative. At least two search
iterations are required because FLAML's one-iteration shortcut does not produce
the selected-recipe log needed for this audit. Logged trials and metric calls
are counted; an exact count of all internal physical search fits is unknown.

LightAutoML uses its official **core AutoML assembly**, not the
`TabularAutoML` preset: one level, `PandasToPandasReader(cv=None,
advanced_roles=False)`, `MLPipeline`, `LGBSimpleFeatures`, and
`WeightedBlender`. Allowed algorithms are `lgb`, `lgb_tuned`, `cb`, `cb_tuned`;
tuned variants use `OptunaTuner(fit_on_holdout=True)`. The external validation
frame is passed explicitly. There is no nested CV, stacking, target encoding,
feature selection, NN, TabICL, pretrained model, or download. The simple feature
pipeline uses training-fitted ordinal categories, dates and numeric features.

The exact installed preset eagerly imports optional components; its import
currently fails on missing `seaborn`, and source also imports TabICL. No stubs,
extra packages or weights were installed to bypass that. The official core
path imports successfully without the preset. It does not expose a supported
locked-composition full-data refit in this adapter: reports say
`full_refit=false`, and `--require-full-refit` explicitly fails. Retained-model
counts and observable Optuna trials are recorded; discarded fits and the total
physical fit count are unknown. `max_trials` bounds FLAML search iterations
globally but LightAutoML trials **per tuned algorithm**. Equal wall time does
not imply equal fit counts.

## Execution, outputs and reproducibility

The strict request contains `backend`, `case_directory`, `split_path`,
`split_sha256`, `input_sha256`, `seconds`, `threads`, `seed`, and optional
`memory_mb`, `cpus`, `deps_path`, `estimators`, `max_trials`,
`require_full_refit`, `adapter_sha256`. Unknown controls are rejected.
`input_sha256` seals exactly `metadata.json`, `task.md`, `data/train.csv`,
`data/test.csv`, `data/data_dictionary.csv`, and `data/sample_submission.csv`.
The coordinator must freeze this request and the shared split before execution.

```bash
/home/lockr/projects/FrankenML_AlphaFuture2026/.venv/bin/python \
  scripts/benchmark_v21_automl.py run \
  --request /absolute/path/to/frozen_request.json \
  --output-dir /absolute/path/to/new_run_directory
```

The exclusive output directory contains the sealed request/protocol, worker
log, result, prediction/submission hashes and `harness_receipt.json`. Existing
directories cannot be reused. There is no automatic retry or backend fallback.
Missing dependencies, partial/malformed child JSON, missing artifacts and
timeouts retain failure receipts. Validation predictions and test predictions
are saved without labels; they remain sealed until the external comparison
barrier. This adapter has no outer evaluator and does not enforce the global
suite barrier itself: the coordinator owns admission and one-shot evaluation.

One process-group deadline covers request verification, imports, preprocessing,
search, any final refit, prediction and publication. At expiry the supervisor
sends SIGTERM, then SIGKILL after at most one additional second of termination
grace. Library timers are advisory. CPU affinity and thread limits are explicit.
`memory_mb` is enforced with **RLIMIT_AS per-process virtual address space**;
it is not an aggregate process-tree RSS/cgroup limit. No stronger memory claim
is made. The child does not receive provider credentials; a Python network audit
hook and offline settings prevent ordinary library downloads. This hook is an
operational safeguard, not an OS-level network sandbox. HOME is inherited
unchanged and never logged; the plotting cache has an explicit output path.

The four proposed small cases are Glass, Vehicle, Auto MPG and Servo. Existing
minimum confirmation requirements make only Vehicle eligible for the current
LLM promotion guard; the other three are backend/tool diagnostics, not four
independent LLM promotion tests. Thresholds are not relaxed for these cases.

## Verified scope

13 focused synthetic/mocked tests passed in 0.280 seconds on CPU 15 with one
thread. They cover exact metrics, split/group/time/confirmation contracts,
unknown controls, label vocabulary, sealed inputs, exact logged refit identity,
malformed child results, memory-label accuracy, unchanged HOME, timeout
retention and output-directory exclusivity. Independent review found no
remaining blocker in the reviewed paths after the receipt and refit-identity
fixes.

Actual synthetic smoke runs used 12 training rows, three test rows, a five-second
global budget and one CPU/thread. FLAML LightGBM regression completed in 0.815s;
classification completed in 0.816s with a verified full 12-row refit. LightAutoML
core LightGBM regression completed in 1.917s, and `lgb` plus `lgb_tuned`
classification in 1.870s (two completed tuning trials), both without full refit.
Other permitted estimator branches were source-reviewed but not smoke-trained.
Initial FLAML one-iteration/log and tiny-class administrative-refit failures are
preserved in separate ignored smoke directories; they are not quality failures
or erased successful attempts. No actual benchmark model fits, APIs or outer
labels were used for this preparation.
The tracked `experiments/v21_release/automl_smoke.json` records all six attempts,
their actual adapter identities, receipts, versions and timings without metrics.

## Primary sources, versions and attribution

The adapter is original integration code; no third-party implementation was
copied. FLAML is MIT-licensed, LightAutoML Apache-2.0-licensed. Their existing
licenses remain in the isolated distributions. Source inspection used the exact
installed wheel files, not just current online documentation:

| Package/file | SHA256 |
|---|---|
| FLAML 2.3.6 METADATA | `6b79125af3d75888a1d4513088f718d4825f9ef014ddfcc1a8eb5793bd2f1920` |
| `flaml/automl/automl.py` | `a122b97dfc3693d0fc8662b58b08242381f0511fba3c00312d7b05875543aa0a` |
| `flaml/automl/state.py` | `7185454d67555146125b95c619f654a662e81f0663393367ccf94611d5236b34` |
| LightAutoML 0.4.2 METADATA | `fe162004745fd883e7f5c999f59441b452bd097fdfd20b182153b447b615763a` |
| `lightautoml/automl/base.py` | `9a86ad8f2efb2dbb155cdbc5633dfc899b0c801e029dcd3cb2973034bd7b1271` |
| `lightautoml/automl/presets/tabular_presets.py` | `175610b9ad706e4a8bb44febbe9b4c230779e2ddf8b749e4686cabf8f7b4e174` |
| `lightautoml/pipelines/features/lgb_pipeline.py` | `6781211bed06d065bef8297388806a9389744821df861fcf4cf9f145e310911b` |

Runtime versions observed in the successful children: NumPy 1.26.4, pandas
2.2.3, scikit-learn 1.5.2, LightGBM 4.6.0, CatBoost 1.2.8, XGBoost 2.1.4.
These are recorded per run; the adapter rejects a mismatched AutoML version.
The complete external dependency tree is **not yet sealed for a future
benchmark**. Version observations and selected source hashes do not replace a
frozen wheel/environment manifest; that seal is required before benchmark
admission.

The official [FLAML task-oriented guide](https://microsoft.github.io/FLAML/docs/Use-Cases/Task-Oriented-AutoML/)
describes explicit validation inputs, while the
[FLAML API](https://microsoft.github.io/FLAML/docs/reference/automl/automl/)
documents logged refits and record-ID budget semantics. The exact release is
[FLAML v2.3.6](https://github.com/microsoft/FLAML/releases/tag/v2.3.6).
LightAutoML's [0.4.2 package release](https://pypi.org/project/LightAutoML/0.4.2/)
and [official core AutoML API](https://lightautoml.readthedocs.io/en/latest/pages/modules/generated/lightautoml.automl.base.AutoML.html)
document the modular assembly; the current online docs may differ from the
pinned wheel, whose hashes above govern this implementation. These are strong
baseline candidates, not a claim of SOTA or parity with published scores.
