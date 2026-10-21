# Classification pipeline audit: exact v7 and v17 public controls

Both archived pipelines completed successfully and published valid, fully refitted classification submissions. On their identical internal split, final Macro F1 is **0.6624279931 for v7** and **0.6624398145 for v17** (difference **+0.0000118215**). This is effectively unchanged descriptive inner performance; it is not evidence of improved official test quality or platform points.

The v17 journal does demonstrate an unsafe *intermediate* partial-refit publication. The completed second refit restored the selected ensemble, so this control does **not** reproduce a degraded final submission or establish the cause of the reported platform zero.

## Scope and immutable inputs

This review reads the root-launched public controls under `public_controls/{v7,v17}/classification`. It launches no models, changes no archive, source, input or runner, and reads no hidden test targets. The only launch override is `FRANKEN_LLM=0`; this is an audit of the offline fallback pipeline. Both receipts confirm source/input files unchanged. Full evidence and artifact hashes are in [classification_pipeline_review.json](classification_pipeline_review.json).

Exact ZIP SHA-256:

- v7: `fcd4f214025559640117dbdf200c1ee5fd11aca23e7ab1358e810931d2193a35`
- v17: `969dc9d68767cdb3f7f5eda2a69f431b7facfd7aaf1fce8adea7e501b0e66210`

Input hashes match. Both parse target `attack_cat`, Macro F1, ten classes, 87,670 training rows, 41,166 test rows and 42 features. Their train and validation index arrays are byte-identical: 69,873 fit rows and 17,797 validation rows, `stratified_group` seed 2026, no exact-feature-group overlap, and no missing class. The rarest validation class has only 17 rows. All class metrics below reuse these already selected-on public training rows.

## Runtime, search and selection

| Observation | v7 | v17 |
|---|---:|---:|
| Exit status | completed / 0 | completed / 0 |
| Wall seconds | 1,310.556 | 2,387.006 |
| Time budget / threads | 10,620 s / 8 | 10,620 s / 8 |
| Trial cap | 36 | 72 |
| Trials attempted / successful | 36 / 34 | 55 / 55 |
| Search termination | trial cap reached | search_exhausted |
| Selected models | 1 | 2 |
| Successful final refits | 1 | 2 |
| Final postprocessing | identity | identity |
| Final inner Macro F1 | 0.6624279931 | 0.6624398145 |

The nine shared recipe fingerprints comprise seven successful recipes with exactly equal scores and best-iteration counts, plus two CatBoost recipes. Six successful recipes have byte-identical validation and test probability arrays; HistGradientBoosting differs only by floating-point roundoff (maximum absolute difference 1.67e-16). This is strong local evidence against a general class mapping or feature-processing regression in the common models.

Both v7 CatBoost drafts fail before training with permission denied reading `/proc/self/statm`; both succeed in v17, whose archive adds that specific read permission. This local v7 failure is not evidence of the unknown platform behavior and cannot explain why v17 received fewer platform points.

The added conditional-domain draft redirects v17 search: **46 of 55 trials** use it. The v7-winning plain LightGBM recipe is never tested in v17. Thus this is a whole-pipeline comparison, not a controlled ablation of domain weighting. The selected domain model reports feature-only domain AUC 0.856802 and effective weighted sample fraction 0.428459 during the inner fit / 0.431029 during full refit. Validation and test labels are explicitly not used by the domain discriminator.

The final selected recipes are:

- **v7:** `t024_d16d2d8b`, LightGBM, 127 leaves, minimum child samples 40, lambda 10, class-weight power 0.5, no added features; 109 selected/refitted trees, weight 1.0.
- **v17:** `t010_5ef9cdf2`, LightGBM, 63 leaves, minimum child samples 20, lambda 2, class-weight power 0.5, conditional domain weighting; 96 trees, weight 0.55.
- **v17:** `t038_c61e02a5`, same capacity/weight settings, conditional domain weighting plus category interactions, frequencies, signed-log features and missing count; 184 trees, weight 0.45.

Both versions choose the `all_origin` final pool. V17's additional family-diverse pool ties the all-origin pool and does not change the selected model families. Group-gated prior postprocessing is rejected with zero gain in both.

## Full refit and the actual partial-publication behavior

All three selected fits use **87,670 feature rows and 87,670 target rows, zero validation rows**, and finish the requested iterations: v7 109/109; v17 96/96 and 184/184. No cooperative deadline is reached. V17 reports no budget-excluded or incomplete participant; its final selection is complete with unchanged membership. It has 8,268.208 seconds available when it plans approximately 138.697 seconds of refit work, so the synthetic budget-removal branch from the earlier audit is not activated.

However, the unchanged v17 archive publishes after each completed member:

1. At 2,333.650 s it publishes the selected two-model checkpoint, inner F1 **0.662439815**.
2. At 2,355.090 s, after only `t010` finishes refitting, it overwrites the CSV with that single member and records lower inner F1 **0.661080038**.
3. At 2,386.466 s, the successful `t038` refit restores both members and inner F1 **0.662439815**.

The weaker partial checkpoint exists for **31.376 seconds**. This confirms the publication behavior on a real run, without proving degraded final quality: the final CSV contains the complete selected ensemble. The current-v18 guard tested in the separate [classification_audit.md](classification_audit.md) addresses this publication rule; it was not present in, and did not alter, these frozen controls.

## Per-class internal diagnostics and final prediction counts

F1 below is computed from saved selected validation probabilities and the public training labels at the same `valid_idx`; it exactly reproduces each reported final selection score. Test counts are predictions only, not test supports or test quality.

| Class | Inner support | v7 inner F1 | v17 inner F1 | v7 predicted test rows | v17 predicted test rows |
|---|---:|---:|---:|---:|---:|
| Analysis | 200 | 0.294872 | 0.269663 | 901 | 705 |
| Backdoor | 181 | 0.222930 | 0.211321 | 1542 | 1276 |
| DoS | 1264 | 0.462645 | 0.480383 | 2214 | 2933 |
| Exploits | 3516 | 0.693463 | 0.672076 | 5419 | 5083 |
| Fuzzers | 1827 | 0.747368 | 0.752750 | 6690 | 6071 |
| Generic | 4070 | 0.989466 | 0.989854 | 9142 | 9172 |
| Normal | 5569 | 0.919928 | 0.926056 | 12858 | 13738 |
| Reconnaissance | 1035 | 0.825623 | 0.824721 | 1656 | 1653 |
| Shellcode | 118 | 0.745763 | 0.754717 | 717 | 512 |
| Worms | 17 | 0.722222 | 0.742857 | 27 | 23 |

No class disappears. V17 lowers Analysis recall from **0.2300 to 0.1800** and Backdoor recall from **0.1934 to 0.1547**, with higher precision but lower F1 for both. Analysis→DoS errors rise from 103 to 130; Backdoor→DoS from 92 to 122. Exploits F1 also declines, while DoS and Normal improve. Thus a near-equal aggregate Macro F1 hides meaningful class tradeoffs.

Shellcode recall falls from **0.9322 to 0.8475**, but precision improves enough for F1 to rise from 0.7458 to 0.7547. Worms has **13 of 17 true positives in both versions**; one fewer false positive raises F1 from 0.7222 to 0.7429. This is a very small support, not robust evidence of a general rare-class improvement. The JSON includes complete per-class precision, recall, support, predicted counts and confusion matrices.

Both final CSVs have 41,166 rows, exactly columns `id,attack_cat`, unique IDs in original test order, no nulls and only the ten training-vocabulary labels. Each is exactly the argmax decoding of its saved final `(41166,10)` probability array; values are finite, row-sum error is at most 4.45e-16, and CSV hashes match provenance. The final label vectors differ on **2,937 rows (7.1345%)**. Without test targets, this measures disagreement only.

V7 retains pre-refit test predictions in `selected_predictions.npz` and writes full-refit probabilities to `final_test_predictions.npz`; v17 updates both. The published CSV matches `final_test_predictions.npz` in both versions. That storage convention difference is not an output-contract failure.

## What this audit establishes

This local control excludes a reproduced target/split/class-mapping/CSV-schema failure, model collapse, incomplete final refit, or final quality loss caused by removing an ensemble member. It identifies changed search allocation, a local v7 CatBoost sandbox failure fixed in v17, and real class-level tradeoffs behind almost equal inner scores. The transient v17 partial-publication weakness is real but repaired by its next refit in this run.

It does not reproduce the unknown platform environment, LLM-enabled execution or scoring transform, and never reads hidden targets. The reason for the platform's zero points remains unconfirmed. No recipe was changed in response to these diagnostics.
