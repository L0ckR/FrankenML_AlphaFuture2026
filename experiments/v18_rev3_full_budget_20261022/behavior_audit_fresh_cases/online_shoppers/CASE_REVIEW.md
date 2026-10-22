# Online shoppers: completed inner behavior audit

Both arms completed naturally and passed their saved harness checks. This audit uses JSON/JSONL evidence only: no prediction arrays, outer labels, additional models or API calls. Exact identities and hashes are in [case_findings.json](case_findings.json); the complete schema-2 audit is [behavior_audit.json](behavior_audit.json).

| Recorded outcome | Offline | Adaptive MiniMax |
|---|---:|---:|
| Wall seconds | 153.622 | 895.080 |
| Successful primary trials | 72/72 | 72/72 |
| Secondary model fits | 0 | 12 |
| Complete final refits | 3/3 | 3/3 |
| Selected inner ROC AUC | 0.938329370 | 0.938965517 |
| API attempts / successful responses | 0/0 | 11/11 |

The shared inner split is stratified by exact predictor groups (`371bc2e1701b28777ef69703`): 7,885 training and 1,982 validation rows, zero duplicate overlap and both classes present in each partition. The public output contract is a probability for `Revenue=1`; both final selections retain identity postprocessing, so this comparison is not a hard-label threshold/F1 result. The saved harness verifies output order, probabilities and source/resource contracts. This auditor did not reopen prediction bytes.

The LLM executed a new duration-per-administrative-page feature, preserved its exact code in subsequent trials and requested three paired secondary checks. Its first primary gain was +0.001111772 AUC, but the first secondary comparison was mixed with mean −0.001015229. A subsequent addition of three explicit duration/count ratios improved its primary parent by +0.000271502 and both secondary folds (+0.000674383, +0.001626592; mean +0.001150488). The next ratio change had a positive primary delta but mixed secondary results (mean +0.000182543, minimum −0.000526527). These are adaptive development checks; none establishes unseen generalization or significance.

All six direct LLM trials trained; three improved their immediate primary parent and three worsened it. Two selected LightGBM descendants retain the generated code and together receive weight 0.72; their complete full-data refits also record feature application and the same source hash. The remaining CatBoost member has weight 0.28. This is actual retained-code evidence as well as structural ancestry, but it does not isolate which change caused a quality difference.

All three secondary results reached ordinary feedback. The final wire retained only `research_002`, the latest mixed result. Its final analysis correctly distinguishes the positive mean from the negative fold, rejects a uniform-improvement claim, and avoids outer/causal claims. The independently checked final citation contract passed. However, the latest LLM class-weight trial's known negative primary parent delta was absent from delivered scalar facts; the review therefore called that direction unresolved from its visible evidence. Accepted citations do not establish complete memory of earlier outcomes.

There were no provider or model errors. The run made 11 successful calls and observed/charged 55,730 output tokens; the held final review reached the provider. All saved payload hashes, exact-or-explicitly-omitted recipes and sampled per-class diagnostic checks passed. No primary semantic duplicates were recorded. Each arm rejected two inferior intermediate refit subsets and published all three complete selected members. The failure-delivery path was not exercised.
