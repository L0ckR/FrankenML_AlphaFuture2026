# Deferred explicit-task contract patch

This is a reviewable proposal for a **new artifact after the frozen rev3 series**. The patch was applied only inside a temporary extraction of exact rev3, never to production, a submission ZIP, or frozen task inputs. It is not evidence of the cause of the reported platform zero.

## Change and scope

[explicit_task_contract.patch](explicit_task_contract.patch) changes only `src/frankenml_data.py`: one existing metrics import and the beginning of `_task_kind`. A supported `Task type:`, `task_type:` or `Тип задачи:` declaration starts a line or a sentence and has priority over background prose. Common Markdown emphasis/bullets and the existing binary/multiclass/unsupervised/learning-to-rank forms are supported. Explicit declarations are checked against the resolved primary metric before the loader chooses a target or output contract.

An explicitly supervised AUC task therefore retains its training target even if later prose mentions or negates anomaly detection. Conflicting declarations, unsupported explicit type values and incompatible type/metric pairs fail clearly instead of switching task family. Same-family repeated declarations remain valid. The existing loader still enforces target availability and probability-output clarity; the patch does not rewrite those contracts.

A separate trailing parenthetical or `#` comment is permitted after an exact supported alias: `Task type: multi-class classification (10 classes)` and `Task type: classification # supervised target label` stay valid. A different supported task name or incompatible supervision mode inside that annotation is rejected. Parenthetical punctuation such as `(e.g. two classes)` does not terminate the declaration. Matched `*...*` and `_..._` emphasis around the field label or value is removed while internal underscores in `task_type` and `anomaly_detection` are preserved. No fuzzy alias matching is added. For example, `classification (not anomaly detection)` is deliberately treated as ambiguous metadata and rejected; ordinary negation in the separate task prose does not override the explicit type.

No model, recipe, feature, metric implementation or `load_task` body changes. Without an explicit declaration the existing fallback is unchanged, preserving legacy affirmative anomaly/ranking/clustering descriptions. Explicit label-free tasks still exclude dictionary-declared reference targets. Text detection remains orthogonal to task routing.

**Limit:** this deliberately does not add general prose/negation understanding. A legacy description with no structured declaration that only mentions or negates anomaly detection can still take the old route. Unknown explicit task aliases now raise rather than falling through; this is intentional ambiguity rejection, but is a compatibility change to review. The parser does not interpret Markdown code fences or quoted examples: a declaration inside a fenced block or blockquote is also recognized, and contradictions with other declarations produce an error instead of silently dropping a supervised target. Documents should keep examples distinct from actual `Task type` declarations. The checked contract does not claim to recognize every natural-language or Markdown representation.

## Completed verification

[verify_patch.py](verify_patch.py) checks the exact archive SHA, extracts its Python files into a temporary directory, uses `git apply --check` and `git apply` only there, and runs isolated subprocesses. No estimator fit, API call, real input array or evaluator label was used. [verification_markdown.json](verification_markdown.json) records the final patch's test output, source hashes and Markdown hashes; protected production Python source, archive and manifest hashes matched before/after.

- **19 new focused tests** in [test_explicit_task_contract.py](test_explicit_task_contract.py) pass after the patch. They include the actual `load_task` target/y retention regression, original-scale regression targets, missing supervised targets, binary and per-class probability outputs, output ambiguity rejection, real label-free AUC anomaly contracts, reference-label exclusion, ranking query/score contracts, aliases, bounded annotations (including `e.g.`), matched Markdown italic wrappers and explicit conflict errors. On unpatched exact rev3, this same suite fails as expected (38 failing subtests and seven errors across 19 tests); not every failure is the original silent-label bug, because some tests exercise the newly specified conflict guards.
- **Eight existing no-fit tests** also pass: three selected loader/contract tests from `test_task_routes_v12.py` and all five positive-class parsing tests from `test_positive_class_v11.py`. Model-fitting methods from the route suite were deliberately not selected. Combined result: **27 tests, OK**, 0.340 seconds reported by unittest; this is not a full-suite result.
- **Both official descriptions and all six frozen descriptions** have identical `(task_type, metric)` before/after the patch, and all match the frozen declared contracts. Only their Markdown and manifest metadata were opened. Exact v7/v17 comparisons are preserved separately in the [prior verified audit](../route_detection_verified_audit.json).

| Description | Preserved route | Preserved metric |
| --- | --- | --- |
| official classification / original_classification_shift | classification | macro_f1 |
| official regression / original_regression | regression | rmse |
| superconductivity | regression | rmse |
| online_shoppers | classification | roc_auc |
| news_title_text | classification | macro_f1 |
| pendigits_cluster | clustering | adjusted_rand |

## Review/apply later

After the frozen measurements finish, review the diff and use a separate source/archive version. From the repository root, `git apply --check experiments/v17_platform_zero_20261021/task_routing_fix/explicit_task_contract.patch` verifies applicability. Applying that patch and copying `test_explicit_task_contract.py` into `tests/` are still pending actions, followed by the normal tests and archive checks. They have **not** been performed on the working source here.

The off-production verifier refuses to overwrite existing evidence. To reproduce, run `.venv/bin/python experiments/v17_platform_zero_20261021/task_routing_fix/verify_patch.py --output verification_recheck.json` with a new output filename. The [initial strict-alias patch](explicit_task_contract.initial.patch) and its [initial verification](verification.json) remain preserved; the [annotation revision](explicit_task_contract.annotations.patch) and its [verification](verification_annotations.json) also remain preserved. The final proposal additionally accepts punctuation inside a single balanced parenthetical and matched Markdown italics, with results recorded in the new evidence file.

## Hashes

| Artifact | SHA256 |
| --- | --- |
| exact rev3 ZIP | `9d84250104f060de0f0ee6aa362a43840dbfd1b06cdca885449ecfba8bfa8765` |
| source patch | `fd3bff1a08ff95560fd5fc3fbed97b298ebeeba407b0112f03c169eb410ba658` |
| focused tests | `0c10d3a3517306bc7b85ff67cf1384bc1ab26b115e4b45748f9ac4d9027b4212` |
| verification script | `6fde7d86498aac2f424abd4a3e4cf151399572b0856b994855ee7fb18255e849` |
| final saved verification | `b051f37e7f50cfa443061ab3b754a7bae80ecfedf8ea0bd6a385c58e262dd2a2` |
| unpatched archived data module | `1281aac620bc335399bd88ab4b0afbf908e686cf38e4711c281bb912ed75a530` |
| temporarily patched data module | `cdf803a10e1349f3b049810b6ffe3308833ce8bf6145fbb97f0832e799e4065b` |
