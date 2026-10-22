# V19: executable research tools for the LLM

The tested V19 candidate is now integrated into the main `src/` after completion of the frozen V18 rev3 series. The rebuilt archive is byte-identical to the already frozen V19 ZIP; its live comparison is running. Sections describing the isolated candidate retain the development history. See the [Russian tool guide](V19_LLM_TOOLKIT.md) and [integration identity check](../experiments/v19_tools_development/integration_verification.json).

Status: implemented in the isolated v19 candidate and frozen as `frankenml_solution_v19_flat.zip` on 2026-10-22 (SHA256 `01fe8383623da0db0f213fcad726e9d93424f7156fa0f60c1251ab61f87fca2f`). All 689 tests passed, including small real supervised/ranking fits and isolated worker checks. No new live MiniMax run or outer scoring has started at this freeze. Production and the running rev3 archive remain unchanged. Measured quality is pending the [frozen comparison](V19_TOOLKIT_COMPARISON_PROTOCOL.md).

The useful minimum is three research actions plus a shared evidence ledger: inspect specified data distributions, retrieve and explain a measured feature program, and test one isolated representation change. Fitted transformations make the third action useful beyond row-wise formulas. Full AutoML frameworks, pretrained weights and additional dependencies are unnecessary for this increment. Implemented contracts are described below; deferred extensions are identified explicitly.

## Existing capabilities and the missing pieces

The allowed environment is `official/requirements.txt`: Python 3.12, numpy 1.26.4, pandas 2.2.3, scipy 1.12.0, scikit-learn 1.5.2 and LightGBM 4.6.0 are sufficient. No dependency change is proposed.

| Current implementation | Practical limit | Proposed increment |
|---|---|---|
| `frankenml_data._build_profile`: bounded numeric shift and category novelty summaries | The LLM cannot ask for a particular omitted column, quantile, histogram or text-length comparison | Explicit, bounded `inspect_data` |
| `frankenml_diagnostics.feature_error_slices`: training-defined numeric bins, missingness, frequent/new categories and text lengths | Mainly one-dimensional slices, normally 16 candidate columns and 8 returned slices; log-loss slices do not equal F1/AUC improvements | Requested-column retrieval first; optional bounded two-predicate search later |
| `feature_delta`: generated/dropped/type-changed columns and a bounded training sample | A new column existing does not establish useful signal | Retrieve exact code, actual transformation metadata and matched parent/child diagnostics |
| `FeatureBuilder`: train-fitted medians/scales/vocabularies, log-skew, frequencies, pairwise operators | Row-wise generated code cannot learn reusable quantiles or numeric category-group moments | Explicit X-only `features.fitted_transforms` |
| `inspect_trial` and `validate_recipe_pair` | Pair validation compares existing recipes; it does not guarantee only one component changed | Locked single-component ablation contract with an effective-config diff |
| `experiment_ledger`: family-best records, last four adverse parent comparisons and last two failures | Older negative secondary results and an abandoned rejection criterion can disappear | Persistent hypothesis/criterion/outcome ledger, with targeted retrieval |

Search trial requests currently use `save_model=full`: ordinary search fits do not retain a fitted model. A cheap posthoc permutation-importance action therefore cannot be promised now. It would require explicit model retention or a separately budgeted refit. Permutation importance measures reliance of one fitted model, with correlated-feature limitations; it does not establish intrinsic usefulness or causality. [scikit-learn 1.5 guidance](https://scikit-learn.org/1.5/modules/permutation_importance.html)

## Primary sources and reuse boundaries

OpenFE's transferable ideas are typed feature operators, assessing incremental value and pruning candidates in stages. Its competition results belong to its own datasets and protocol; they are not evidence of grandmaster-level performance of this agent. [ICML 2023 paper](https://proceedings.mlr.press/v202/zhang23ay.html)

The inspected OpenFE operator implementation contains group mean/std and arithmetic operators. Its public `utils.transform` concatenates training and test rows before evaluating global operators. That transductive behavior is deliberately excluded from our design: every fitted statistic must be learned within the training partition of each fit. Our independent implementation also uses population standard deviation, explicit missing/unseen keys and append-only columns. [Pinned operators](https://github.com/IIIS-Li-Group/OpenFE/blob/3e3bdf9f5b972e214e018c22f6f9f456a47b416e/openfe/FeatureGenerator.py), [pinned transform function](https://github.com/IIIS-Li-Group/OpenFE/blob/3e3bdf9f5b972e214e018c22f6f9f456a47b416e/openfe/utils.py)

Slice Finder motivates interpretable, sufficiently supported regions where a measured model makes errors. SliceLine shows how conjunction search can be bounded and pruned. These support a small extension to existing diagnostics, not a claim that the highest discovered slice is independently significant. Adaptive slice selection, repeated inspection and correlated rows still require care. [Slice Finder, v3](https://arxiv.org/abs/1807.06068v3), [SliceLine author paper](https://mboehm7.github.io/resources/sigmod2021b_sliceline.pdf)

The inspected DataDome implementation scores a region using both excess mean error and a size penalty. Its minimum-support setting is useful, but minimum support alone does not prove statistical significance. We would implement a small bounded search ourselves; installing `sliceline` is outside the existing requirements, and its inspected 0.2.14 package metadata declares Python below 3.12. [Pinned scoring implementation](https://github.com/DataDome/sliceline/blob/6e70f4f0a4198e0590789d06c16f236724856307/sliceline/slicefinder.py), [package metadata](https://github.com/DataDome/sliceline/blob/6e70f4f0a4198e0590789d06c16f236724856307/pyproject.toml)

Failing Loudly motivates comparing distributions and using evidence to investigate shift. Our proposed marginal diagnostics are smaller than the paper's methods, which include dimensionality reduction and domain discrimination. Detectable covariate shift is not itself evidence that predictions became worse. [NeurIPS 2019 paper](https://papers.neurips.cc/paper_files/paper/2019/hash/846c260d715e5b854ffad5f70a516c88-Abstract.html)

| Source inspected | Pinned version / commit | License and attribution | Use here |
|---|---|---|---|
| OpenFE, IIIS-Li-Group | `3e3bdf9f5b972e214e018c22f6f9f456a47b416e` | [MIT, copyright 2022](https://github.com/IIIS-Li-Group/OpenFE/blob/3e3bdf9f5b972e214e018c22f6f9f456a47b416e/LICENSE) | Operator/pruning ideas; no copied code |
| DataDome SliceLine | tag `0.2.14`, commit `6e70f4f0a4198e0590789d06c16f236724856307` | [BSD-3-Clause, Sliceline developers](https://github.com/DataDome/sliceline/blob/6e70f4f0a4198e0590789d06c16f236724856307/LICENSE) | Bounded conjunction/support ideas; no package or copied code |
| scikit-learn | `1.5.2` | [BSD-3-Clause, scikit-learn developers](https://github.com/scikit-learn/scikit-learn/blob/1.5.2/COPYING) | Existing dependency; public QuantileTransformer API |
| SciPy | `v1.12.0` | [BSD-3-Clause, Enthought/SciPy developers](https://github.com/scipy/scipy/blob/v1.12.0/LICENSE.txt) | Existing dependency; public distance/test APIs |
| LightGBM | `v4.6.0` | [MIT, Microsoft](https://github.com/lightgbm-org/LightGBM/blob/v4.6.0/LICENSE) | Already allowed; no new domain-classifier fit in this increment |

No external source snippet is copied in this change. API use and independently written implementations inspired by a method are distinguished from source reuse. Any later actual adaptation of MIT/BSD code must retain its applicable copyright, license/disclaimer and pinned provenance. Paper ideas are paraphrased; publication does not by itself grant a code-reuse license.

## 1. Targeted distribution inspection

`inspect_data` accepts one to three distinct feature names (at most 240 characters each), with an optional existing trial ID. It inspects raw features or that recipe's row-code and explicit fitted-transform representation; the returned stage is explicit. It does not silently claim to reproduce temporal-history features or the estimator's final encoded matrix. No target/prediction paths are accepted and no predictor is trained.

Each split uses a deterministic sample of at most 4,096 rows. Numeric output includes counts of missing/nonfinite values, original-unit quantiles, training-defined histograms, KS statistic, histogram total variation and fraction outside sampled training support. No p-values, Wasserstein statistic or accuracy estimates are emitted. Category summaries use six frequent training categories plus remainder, and distinguish unseen sampled categories and missing values. Text summaries expose character/word counts, empty/missing values and processing caps, without raw texts. Training-only Spearman correlations cover requested numeric columns.

All inference splits reuse training-derived boundaries/categories. Sample-based support is explicitly narrower than complete-data support. Extreme finite numeric values are handled without silently emitting nonfinite JSON statistics. Numerical facts are catalogued only after context packing. The full report is saved; compact reports retain exact values, hashes and omissions. Oversized delivery may require requesting one column at a time.

`inspect_errors` accepts an existing successful supervised trial and one to three columns in the same declared feature representation. It uses that trial's aligned primary validation predictions, training-defined boundaries and minimum-support slices. Classification slices measure log loss even if the primary metric is F1/AUC; they are descriptive adaptive evidence. Bounded conjunction mining and posthoc permutation importance are deferred, not exposed as available tools.

## 2. Measured feature-program and error inspection

Extend `inspect_trial` to retrieve the exact applied feature program/code hash, exact effective recipe or explicit `recipe_missing`, feature delta and fitted-transform metadata. Distinguish requested code, code that executed and features present in the fitted model. Preserve dictionary units; a numeric code for a year/category is not evidence for calendar-age arithmetic.

Add targeted error-slice retrieval for specified columns and, when useful, a measured parent/child pair on the same validation rows. The first increment can reuse existing one-dimensional bins. A later depth-two extension can cap 64 atomic predicates and 256 conjunctions, enforce support before scoring, and report counts/error changes rather than only ranked slice names. Fixed discovery/confirmation subsets must respect the existing group/time structure; both remain inner data, and repeated adaptive access prevents calling confirmation an untouched final test.

Classification log-loss slices must remain labelled log-loss even when the selection metric is F1 or AUC. Small slices with one class cannot support AUC. Regression diagnostics should separate squared/absolute error from signed residual bias. Existing per-class recall/precision and ranking query summaries should remain available, rather than forcing every task into a row-wise loss.

## 3. One-component transformation ablation

Proposed `ablate_feature_change(parent_trial_id, change, criterion)` requires a measured successful parent, an explicit one-component change and a rejection criterion. Supported first changes: add/remove one fitted numeric transform; add/remove one group-stat specification; or explicitly replace/remove a row-wise feature program. Do not silently erase inherited code. A feature-code replacement can contain multiple output columns, so the tool must state that it isolates the program as a whole, not each formula.

Lock model family/parameters, seed, row weights, target transform, split and training budget. Produce an effective-config diff before fitting and reject unrelated changes after override/sanitization. Use paired fits on the same existing primary/secondary partitions; never compare a cheap truncated parent to a fully funded child without exposing that difference. A cache identity needs effective recipe, feature-code hash, split identity, seed and execution budget/caps. Timeout/failure receipts are evidence, not reusable successful fits.

Suggested ceiling: two additional folds/four fits, at most 300–600 seconds and at most 20% of run wall time, only after protecting refit, final review, ordinary feedback and a follow-up candidate. The actual implementation must use the engine's budget admission and receipts. Secondary fitted models do not enter the final ensemble. Persist failed or negative outcomes as well as gains. Paired inner improvement is evidence to guide search, never an outer-performance claim.

### Staging fitted-transform contract

Implemented independently in `experiments/v19_tools_development/staged_source/frankenml_fitted_transforms.py` with `FittedTransforms(config).fit(X)`, `transform(X)`, `fit_transform(X)` and `metadata()`. There is no target argument and no test concatenation. Planned integration location is `features.fitted_transforms`, disabled unless explicitly configured.

```json
{
  "numeric": [
    {"column": "amount", "kind": "quantile_normal", "n_quantiles": 128},
    {"column": "duration", "kind": "winsorize", "lower": 0.01, "upper": 0.99}
  ],
  "groups": [
    {"by": ["segment"], "columns": ["amount"], "statistics": ["mean", "std", "count", "deviation"]}
  ]
}
```

Names above are illustrative generic inputs, not automatic dataset recipes. Numeric kinds are `quantile_normal`, `quantile_uniform`, `winsorize`; originals are preserved. Quantile distributions are fitted on a deterministic sample of at most 10,000 finite training values, with at most 256 landmarks. Standard sklearn raw-value fitting is used: preliminary max-absolute scaling can collapse otherwise different normal quantiles because of the library's absolute endpoint tolerance. Nonrepresentable interpolation is rejected explicitly. Unseen numerical extremes saturate at fitted support; constant training columns map finite inputs to 0.5/uniform or 0/normal, while all-missing fitted columns remain unavailable/NaN. Quantile transforms can change correlations and are not universally helpful. [QuantileTransformer 1.5.2](https://scikit-learn.org/1.5/modules/generated/sklearn.preprocessing.QuantileTransformer.html)

Group statistics use training X only, population std (`ddof=0`) and finite-value counts. Training-row self-inclusion is explicit; it is not a target encoding, target history or leave-one-out estimate. It can create a train/inference representation difference for small groups, which requires ablation. Missing keys have a distinct learned bucket; genuinely unseen keys yield count zero and unavailable moments/deviation. Composite keys are typed tuples, not concatenated strings.

Caps: eight numeric specs, four group specs, two keys and eight aggregated numeric columns per group, 24 generated columns total and 10,000 retained keys per group. Oversized requests and name collisions fail clearly. Group strings are limited to 4,096 characters. Unknown options, duplicates, boolean integer parameters and unsupported scalar keys are rejected. Original columns, dtypes, index and nested attrs survive unchanged; inference has the same column order and semantic dtype schema. Integer/float and object/string/category transitions are allowed; numeric-to-string, bool-to-number and datetime timezone changes fail. Metadata is detached and JSON-safe; fitted state is pickleable. Overflowing deviations become NaN with an explicit metadata policy.

Integration must fit this module inside each inner training fold and independently during full refit, then serialize its state with the model. Preserve its config through override, sanitization, effective recipe/fingerprint and context packing. Tests of the module alone do not establish that these integration requirements hold. [scikit-learn leakage guidance](https://scikit-learn.org/1.5/common_pitfalls.html)

The isolated `.local_setup/v19_candidate` now connects the module to FeatureBuilder, candidate normalization/fingerprints and the LLM vocabulary. `selected_columns`/`drop_columns` constrain the source frame before fitted transformations; outputs are appended in canonical order and enter the usual builder. Metadata separates generated, retained and constant-dropped outputs. Defaults, declaration ordering and mergeable group specs normalize to one execution identity. Unsupported active transforms are rejected for `text_linear` (which has a different builder) and unsupervised families; tabular supervised families and the two rankers are supported. The shared normalizer is available for the LLM sanitizer to call before worker admission. This is an isolated candidate, not a change to the frozen executor.

## Shared hypothesis and negative-evidence ledger

Record a hypothesis ID, parent/effective change hash, expected mechanism, measurable rejection criterion, cited delivered facts and subsequent primary/secondary outcomes. Store the criterion before fitting. The result should distinguish supported, refuted and inconclusive, including when the measured metric differs from the requested criterion or the fit failed. An LLM may revise a hypothesis, but the revision and contrary evidence remain visible.

Final review should retrieve relevant negative evidence for every selected LLM ancestry even when old, and label omitted records explicitly. Fact IDs, parent comparisons, tool outcomes and exact-or-missing recipe/code status must survive through the existing final context packer. Generate the citation catalog from that delivered payload. Citation validity proves correspondence with a recorded value, not a sound causal interpretation or useful intervention.

## Verification and frozen quality study

The final isolated candidate passed 689 tests in 26.185 seconds. Coverage includes strict transform configurations and caps; train-only quantile/group state; unseen/missing keys; immutable inference state; output schema; pickle and full refit; supervised and ranking estimators; exact parent overrides; unknown column rejection at the actual representation stage; distribution/error facts after context packing; generated-code ablations; secondary-fit cache identity; worker toolkit flags; incomplete-fold rejection; and negative evidence retention. A byte-only comparison across pickle round trips was corrected after proving equal structural state but different pickle string memoization; each object's state must still remain byte-identical across inference.

Independent review found and fixed two tool bugs before freezing: unexecuted planned folds could be omitted from an acceptance decision, and whole-action cache replay could retain the old nonzero fit counter. Independent provenance-auditor tests also now reject changed per-fold arithmetic, memory recipe IDs, source-page completeness, representation scope and cache counts. Test logs and source hashes are in `experiments/v19_tools_development/release_verification.json`.

The comparison freezes two previously exposed original diagnostics plus two new public tasks: UCI Appliances Energy Prediction (chronological holdout with a 24-hour embargo) and PriceRunner product classification (complete product/duplicate-title components, with titles and merchant features). Source/license/novelty/input hashes are fixed in `experiments/v19_holdout/data_manifest.json`. Original data are not relabeled as fresh. The earlier South German Credit proposal was rejected as potentially derivative of a previously used task.

Both arms use the same archive and live MiniMax, with the toolkit disabled/enabled, under equal 10,620-second, 72-primary-trial and 12-API-call ceilings. Independent fixed references on the two new cases use 600 seconds and eight threads; this unequal-compute baseline comparison is explicit. All eight agent and two reference completion receipts precede the one-shot outer evaluation. No task-specific feature recipe or outside model is added to the agent. See [the protocol](V19_TOOLKIT_COMPARISON_PROTOCOL.md).

Acceptance criteria are adaptive development checks, not global preregistration or independent significance: a later action can revise a threshold after earlier evidence. Valid citations prove correspondence to delivered measurements, not sound reasoning or positive transfer. No SOTA, Kaggle Grandmaster or Boosters score claim follows from these tests.
