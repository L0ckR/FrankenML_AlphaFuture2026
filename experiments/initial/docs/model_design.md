# Model and feature design

The tabular backend is implemented locally in `frankenml/models.py`,
`frankenml/features.py` and `frankenml/supervised_features.py`. It does not use an
agent framework or a pretrained predictor. Candidate dictionaries select from
explicit estimator and parameter allowlists; these modules do not execute
generated code, read datasets from disk, or contact an external service.

## Release policy and evaluation status

The final release defaults to `portfolio`. The original predeclared internal
selection rule chose `graph` before outer results were revealed; that decision
remains in [freeze.json](../benchmarks/freeze.json). After disclosure,
`portfolio` had the best observed outer RMSE and Macro F1 among the three
evaluated policies and was selected for release. This second decision is
recorded separately in [release_selection.json](../benchmarks/release_selection.json).
The outer data are now part of development selection, so their scores are not
an independent quality estimate for the post-selected release. Official
organizer test labels are unavailable.

Only the two default-policy values in `frankenml/config.py` changed after
disclosure; model recipes, feature transformations and training algorithms
were not retuned. The `greedy` and `graph` alternatives remain available through
explicit `--policy` arguments, with the same implementations and shared backend.
The benchmark production SHA-256 is
`30e6ef5c21194a48186966e933c67525027c6dacc50282c7ad4699295a5be591`;
the release SHA-256 is
`e98734dbed6d82e12acdf5655fd8f38ff1e3990ca3642e5cf8acaa750840c028`.
The exact original source is retained in `benchmarks/frozen_source`; use its
`solution.py` for replay of the old source version. An explicit policy on the
current CLI selects the same algorithm but does not restore the old source
hash or make the disclosed outer independent again. See the
[evaluation protocol](evaluation_protocol.md) for the two-stage record.

## Training and inference contract

`fit_predict` trains one candidate using the training partition and optional
validation labels. It returns validation and test predictions, a pickleable
`ModelBundle`, feature importance where supported, timings and metadata.
`predict_bundle` reuses exactly the saved transformations. Classification
predictions always have one column for each original integer class index.
Training labels are remapped to consecutive local indices when a fold lacks a
class, and prediction columns are restored afterward. Validation rows whose
class is absent from training are excluded from library early stopping only;
they remain in returned validation predictions and the caller's full metric.
Their count is reported in metadata.

`best_iteration` is a count, not a zero-based index. Passing it through
`candidate.params.best_iteration` fixes the requested iteration count for a
full-data refit without an internal validation split. Constant-only inputs and
single-class training partitions have deterministic fallback estimators.

## Train-only feature fitting

`FeatureBuilder` has no target argument. Numeric coercion decisions, constant
column removal, category vocabularies and frequencies, rare-category pooling,
numeric medians, robust scales and skewness decisions use only `X_train`.
Validation and test transformations do not update any fitted state. Input
DataFrames are not mutated, including when infinities are replaced by missing
values internally.

Native categorical representations are used for CatBoost, LightGBM and
XGBoost. CatBoost receives strings; the other two receive pandas categoricals
with the stored training vocabulary. Linear models use a train-fitted sparse
one-hot representation plus scaled numeric features. ExtraTrees receives
numeric category codes and imputed numerical values. HistGradientBoosting
receives bounded category codes and treats unknown categories as missing.
Linear one-hot encoding ignores previously unseen levels.

Numeric-looking string columns can be coerced to numeric features by the
default `numeric_coercion` option. A dictionary categorical role currently
produces `object`, not necessarily `pd.CategoricalDtype`, so codes such as
`"01"` and `"02"` are not guaranteed to retain categorical semantics through
this coercion. A candidate can disable numeric coercion. Original submission
IDs and target labels are handled separately and retain their lexical values.

Optional features include train-frequency encoding, missing-value counts and
indicators, log transforms of nonnegative skewed columns, row aggregates of
numeric features standardized with training medians and interquartile ranges,
bounded categorical crosses, and explicitly specified or bounded generic
numeric interactions. No public dataset names, targets, or task-specific
column combinations are embedded in these implementations.

## Objectives, weights and early stopping

Classification sample weights are computed from training class counts alone.
`class_weight_power=0` means no class reweighting; powers above zero interpolate
toward inverse-frequency weights. The candidate's power is recorded, and
validation sample weights are never supplied. CatBoost's explicit
`use_weights=false` option is emitted only when non-default training weights
exist: CatBoost 1.2.8 rejects that option if object weights are absent or all
equal one. Without the option, default-weight evaluation is already
unweighted.

| Family | Validation selection |
| --- | --- |
| CatBoost | Native RMSE, MAE and R² on an untransformed target; a custom raw-scale metric for transformed targets and RMSLE. Native unweighted Macro F1, weighted F1, accuracy and binary F1, balanced accuracy and ROC-AUC where applicable. Binary native PRAUC is a stopping surrogate for the project's average precision. Multiclass ROC-AUC, PR-AUC and balanced accuracy use logloss as the stopping surrogate. |
| LightGBM | Custom unweighted evaluator for the requested supported metric; the final chosen iteration is retained on normal early stopping or the cooperative deadline. |
| XGBoost | Custom requested-metric cost, with sign adjusted when larger values are better. Prediction uses its best iteration. |
| HistGradientBoosting | The caller's validation split is evaluated between batches of 32 iterations. No random internal validation partition is created; the best evaluated checkpoint is retained. |
| ExtraTrees | Trees are added in batches of at most 32 until the configured count or cooperative deadline. There is no validation-based early stopping. |
| Linear models | The specified solver and iteration cap are used; there is no validation-based early stopping. |

The caller scores every candidate on its full validation prediction array and
the requested metric. A surrogate used by one library for stopping therefore
does not replace the external candidate-comparison metric.

Native binary CatBoost PRAUC and average precision differ: for labels
`[0, 1, 0, 1]` and scores `[.9, .8, .7, .6]`, the native value is `1/3`,
whereas average precision is `0.5`. The latter is the task comparison metric.
For RMSLE, backend stopping evaluators clip negative predictions to zero,
whereas final validation rejects negative predictions. An untransformed-target
candidate can therefore finish training but be rejected on final RMSLE;
the controller records a failed candidate and preserves its prior submission.

Near exact class ties can also make a library's native class decision differ
from `argmax` of its rounded probabilities. In a diagnostic balanced toy case,
two winning logits were `0.005296375286097851` and
`0.005296375286097852`, but both probabilities rounded to
`0.3350940918990528`. CatBoost's native Macro F1 was `0.7222222222222222`,
while the returned-probability argmax scored `0.4444444444444444`. This was a
floating-point tie, not a different Macro F1 definition: native class
predictions reproduced the library score exactly. The caller's recomputed
prediction-array metric remains authoritative for candidate selection.

Regression supports no target transform, `log1p` for nonnegative targets, and
`signed_log1p`. The search interface currently admits `none` and `log1p`;
`signed_log1p` is a tested backend capability, not an end-to-end search option.
Predictions are inverted before returning them. With a
transformed target, RMSE and MAE selection are computed in original target
units; for CatBoost, raw RMSE also gives the same iteration ordering as raw R²
on a fixed validation set. Inverse transforms have finite clipping to prevent
overflow. A log-transformed training objective can still underpredict large
targets: raw-scale selection measures that effect but does not eliminate it.
Such a candidate must earn its place through validation or blending.

The application copies the selected iteration count into a refit candidate,
then applies its parameter guard. That guard has a lower bound of 20, so a
selected count below 20 is raised to 20 rather than transferred exactly.

## Optional strict temporal history

`features.temporal_history` enables a separate supervised transformer for
regression. Configuration specifies a time column, one to three entity keys of
two to five columns, and a smoothing strength. This component uses training
labels, and validation labels are never passed to it.

Training rows are aggregated by exact composite entity key and period. Each
table stores cumulative sums, squared sums and counts, together with the mean
of the last recorded period. Both training-row and inference-row features use
a backward as-of lookup with `allow_exact_matches=False`. Consequently, a row
at time `t` can use only training labels whose time is strictly less than `t`.
The entire current period and all future periods are excluded, including when
an inference query refers to a historical time inside the training range.

The same strict lookup constructs the global prior used to smooth a nonempty
entity mean. It never uses the mean of all training labels for early training
rows. A key with no prior history, or a row with missing time, receives zero
mean, standard deviation, count and last-period mean plus an explicit
cold-start flag. Missing key components have stable representations, numeric
integer/float forms are normalized, and length-prefixed composite strings
avoid hash collisions.

The encoder's usefulness depends on a meaningful time variable and entity
definitions that actually identify repeated objects. Sparse histories,
coincidental key matches, changing entities and temporal shifts can hurt
generalization. The feature backend activates it only in explicitly configured
candidates; the default engine automatically proposes such candidates when its
feature-only temporal/repetition checks pass (`FRANKEN_TEMPORAL_HISTORY=1`).
It should be compared against the
same non-history candidate under forward validation; it is not an assumed
improvement. In the original comparison, history hypotheses and their internal
comparisons were fixed before outer disclosure. The later release-policy
selection used the revealed outer metrics; it does not provide independent
evidence for the history component or for the final release.

## Resource limits and verification

All learners are forced to CPU execution with at most the caller's thread
count, capped at eight. CatBoost file writing is disabled. Library callbacks
or incremental batches cooperate with `max_seconds`; they cannot interrupt
feature construction, a long individual iteration or an uninterruptible
solver call. The worker process must enforce the hard wall-clock limit and
reserve time for prediction and final output. `fit_seconds` is measured before
prediction; `metadata.total_seconds` also includes prediction and importance
extraction.

`tests/test_models.py` preserves small synthetic checks for train-only feature
state, input immutability, same-period/future-label invariance, historical-query
isolation, cold starts, missing keys, original-scale transformed-target
metrics, global multiclass probability alignment, serialization, and the
CatBoost default/non-default-weight metric compatibility case. These tests
check contracts and leakage boundaries; public-task runtime and quality
claims require the separately recorded full experiments.
