# Task-route compatibility: exact v7, v17 and frozen rev3

A generic parsing regression is reproduced: **v17 can silently turn an explicitly supervised classification task into label-free anomaly detection because the prose merely mentions or negates anomaly detection**. The same code remains in frozen v18 rev3. It does **not** trigger on either supplied official description or any of the six frozen benchmark descriptions checked here. This is not evidence that it caused the reported Boosters zero, and does not justify interrupting or restarting the current suite.

Only exact ZIP source, Markdown task descriptions and small synthetic labeled loader fixtures were used. No real input arrays, evaluator labels, predictions, model fits or API calls were read or run. Production source, ZIPs and frozen inputs were not changed.

## Confirmed new behavior

The v7 loader selects classification/regression from the resolved primary metric. v17 adds `_task_kind`, which searches the entire description for `anomaly detection`, `outlier detection`, Russian anomaly phrases, and some clustering phrases. It does not first recognize an explicit supervised declaration or negation. On the anomaly path, `load_task` then sets `target=None`, `y=None`, removes dictionary-declared targets from predictors and selects `anomaly_scores` output. This can produce a valid but semantically wrong task configuration without raising an exception.

| Synthetic description, with the stated primary metric | Exact v7 | Exact v17 and rev3 |
| --- | --- | --- |
| `Task type: classification`, ROC AUC; `Do not perform anomaly detection; this is supervised learning.` | classification | anomaly_detection |
| `Task type: classification`, ROC AUC; background says `outlier detection` was used in an earlier cleaning project | classification | anomaly_detection |
| `Task type: regression`, RMSE; `Do not perform anomaly detection.` | regression | ValueError requiring an anomaly metric |
| `Task type: classification`, Macro F1; `Это не задача кластеризации, нужны известные метки классов.` | classification | ValueError requiring a clustering metric |

The first two were also exercised through full `load_task` on 40 synthetic labeled rows, a two-row feature-only test, a dictionary-declared target, and an explicit positive-class probability output contract. v7 preserves `target="label"`, both class labels and training targets. v17/rev3 silently discard them and return anomaly scores. No estimator is constructed or trained by these probes.

An ordinary supervised fixture with an explicit text column remains classification in all three versions; v17/rev3 additionally identify `comment` as text. The text detector adds feature metadata after route selection and does not itself change the task kind. An explicitly primary Macro F1 with NDCG@10 in a separate auxiliary paragraph also remains classification. Genuine clustering and ranking controls route correctly in v17/rev3; those metrics are unsupported by v7. These controls cover the stated examples, not every possible Markdown wording.

## Official and frozen descriptions

The two official task Markdown files route to classification/Macro F1 and regression/RMSE in all three archives. Existing full-input [classification](classification_audit.md) and [regression](regression_pipeline_review.md) audits had already confirmed matching target/input/output handling for those actual tasks. This new probe repeats only their description parsing and does not reopen their data arrays.

All six task Markdown byte hashes match the frozen rev3 input manifest. Both v17 and rev3 produce exactly the declared routes and metrics:

| Frozen case | Route | Metric |
| --- | --- | --- |
| original_regression | regression | rmse |
| original_classification_shift | classification | macro_f1 |
| superconductivity | regression | rmse |
| online_shoppers | classification | roc_auc |
| news_title_text | classification | macro_f1 |
| pendigits_cluster | clustering | adjusted_rand |

V7 matches the five supervised cases; its failure to parse Pendigits ARI is absence of clustering support, not a new supervised-route regression. The current six-case series therefore does not exercise this newly reproduced ambiguity. Unknown platform descriptions remain unavailable.

## General correction proposed after the frozen series

1. Resolve an explicit, scoped task-type declaration first, including supported Russian declarations. An explicit classification/regression declaration must not be overridden by incidental prose or a negated task name. Reject contradictory explicit declarations rather than picking one silently.
2. Validate the primary metric, dictionary/target presence and requested output contract together. A supervised declaration requires retained training targets. Explicit unsupervised intent may deliberately exclude reference labels; label presence alone must not override that intent. An incompatible metric/output should produce a clear contract error, not silently choose a different learning problem.
3. Without an explicit declaration, use the metric and data contract, and require affirmative, scoped evidence before selecting a label-free task. Avoid an unbounded prose regex that changes the route from a background example. A ranking metric and a supervised-classification declaration should be diagnosed as conflicting instructions.
4. Keep text-column detection orthogonal to task kind. Protect all eight checked official/frozen descriptions and the positive clustering/ranking/anomaly controls. Add negative/background/multilingual cases and assert actual `load_task` target retention, not just a returned route string.

This is a proposal only. Any implementation should follow completion of the frozen twelve-run series and receive its own source/archive version. Existing results and descriptions must not be rewritten to accommodate it.

## Reproducibility and limits

[Verified machine-readable evidence](route_detection_verified_audit.json), SHA256 `3fb88a2c58d367937b6dc2db67bd3d2e58eb82496ffe0cac71913e798b98c95a`, contains 17 parser cases and three full synthetic loader probes per archive, task-description hashes and exact route-function source. The [final wrapper](route_detection_final_probe.py) uses the preserved [base probe](route_detection_probe.py); both source hashes are recorded. Run with the repository's existing Python environment; the wrapper refuses to overwrite its evidence output.

Two earlier fixture outputs are retained honestly: [initial probe](route_detection_audit.json) omitted an explicit probability output declaration, and [intermediate probe](route_detection_final_audit.json) exposed v7's already known positive-class trailing-period parsing issue. The verified fixture supplies a complete probability contract and ends `Positive class: 1` without punctuation. Those fixture corrections do not change any archived parser or dataset, and no quality score was involved.

Archive SHA256: v7 `fcd4f214025559640117dbdf200c1ee5fd11aca23e7ab1358e810931d2193a35`; v17 `969dc9d68767cdb3f7f5eda2a69f431b7facfd7aaf1fce8adea7e501b0e66210`; rev3 `9d84250104f060de0f0ee6aa362a43840dbfd1b06cdca885449ecfba8bfa8765`. The v17/rev3 `_task_kind` function source has identical SHA256 `ab6a40339caa38683f721dba76d96d579719c9c4e92da4b63adb7ab8ac0fb8d3`.
