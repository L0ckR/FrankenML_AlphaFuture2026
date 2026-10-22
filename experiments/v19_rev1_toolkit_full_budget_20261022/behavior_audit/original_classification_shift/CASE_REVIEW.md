# V19 rev1 original classification: completed inner behavior audit

Both classification arms completed naturally with harness PASS. The ordinary toolkit-on planner and final review ran successfully; the previous local memory-serialization `TypeError` did not recur. This is an execution finding, not an outer-quality result. The whole study still awaits its completion barrier; no outer/evaluator labels, prediction values, CSV/NPZ or model artifacts were opened for this audit.

## Frozen identity and comparability

- Archive SHA256: `6cd14f55c8beaaadb21b7d63b8657c09152f953aa6e9c2d8e4fb03cee45385a4`.
- Plan SHA256: `8a25aab3be8b3f2c9e61ae6170d60dbd46e4ba0b0e09bbb20027c844fd0ffd45`.
- Schema-3 auditor SHA256: `7a60c0876b23d68d58a21b9d47aa7ea1189d4005b4476965009578601fd04e43`.
- The first nine primary effective recipes, scores and split identities match exactly. The recorded primary split contains 59,687 training and 14,822 validation rows, with zero duplicate-group overlap and all ten classes on each side. This original-task split is previously exposed development evidence, not a fresh holdout.
- All 17 saved request-context payload hashes reproduce exactly from the saved payload. All 153 worker request/result pairs report the intended toolkit flag: off 72 primary + 3 refit; on 72 primary + 4 secondary + 2 refit.
- The audit imports no agent modules and does not evaluate or fit anything. It reads saved JSON/JSONL, including the agent's already-recorded feature-only distribution summaries; it never reads their underlying rows.

## Completed activity

| Observation | Toolkit off | Toolkit on |
|---|---:|---:|
| Wall time | 3,667.229 s | 3,791.634 s |
| Primary trials / successful | 72 / 72 | 72 / 72 |
| Direct LLM primary trials | 5 | 3 |
| Physical secondary fits / successful | 0 / 0 | 4 / 4 |
| Full refits / complete | 3 / 3 | 2 / 2 |
| HTTP attempts / valid responses | 7 / 7 | 10 / 8 |
| Successful ordinary planner responses | 4 | 5 |
| HTTP timeouts | 0 | 2 |
| Local planning/review errors | 0 / 0 | 0 / 0 |
| Final review | accepted, call 7 | accepted, call 10 |
| Known output tokens / charged budget | 50,865 / 50,865 | 50,148 / 56,548 |
| Selected direct LLM / LLM ancestry weight | 0 / 0 | 0 / 1.0 |
| Selected actual generated-code weight | 0 | 1.0 |
| Fitted-transform proposals / executions | 0 / 0 | 0 / 0 |

The on timeouts occurred on planner calls 6 and 7, after inspection results had been delivered. They are not local serialization failures and do not provide successful responses to that feedback. Calls 8 and 9 subsequently succeeded. Both final reviews were accepted and did not change selection. All 30 off and 52 on structured citations match delivered facts; that checks cited scalar values, not the correctness of every prose inference.

Both arms hit the 72-primary ceiling, not the 10,620-second wall ceiling. Five/two API calls remained after off/on review, but the measured largest-output reserve made further research/codegen inadmissible. The ceiling and conservative reservation explain why these are approximately hour-long searches rather than full three-hour searches.

## On: measured ablation, feedback, deletion and later code retention

The first generated feature was `dash_log_rate = (service == '-') * log1p(max(rate, 0))`, code SHA256 `a40b4b9e92c45cd405b0d3242520097c75ee232edcd4507af252dbdeab8876ab`. Trial `t009_7e5f5267` changed only that code relative to `t005_fea5f84d` and gained 0.0013868324 on the primary inner split.

Call 3 requested `ablate_feature_code` with explicit criterion `{minimum_utility_gain: 0.0, require_all_folds: true}`. `research_000` compared the locked recipe with and without the entire generated program on two secondary splits drawn only from primary training rows. The synthesized no-code baseline is not a primary trial. Four physical fits completed, with no cache reuse or duplicate execution identity. The candidate-minus-no-code gains were **−0.0095572523 and −0.0050390245**, mean **−0.0072981384**; the structured criterion correctly evaluates to **failed**.

That adverse result was delivered in every subsequent on context, calls 4–10. Calls 4/5 carried it both directly and in memory; calls 6–10 retained it through memory after the latest direct tool result changed. All archived-memory identities, adverse counts and visibility checks pass. Successful calls 4, 5, 8, 9 and 10 cite contrary scalars; timeout calls 6/7 do not constitute successful feedback. The final review still says that both folds were negative and the small primary gain was not confirmed. It does not relabel the failed criterion as a pass.

The actions after this evidence were distinct:

1. **Call 4** returned to the existing no-code parent `t005`, changed only `class_weight_power` 0.5 → 0.75 and trained `t010_66616cc9`. Its primary parent delta was −0.0040521052. This was a no-code parent selection, not a deletion operation.
2. **Call 5** requested distribution inspection, described below.
3. **Call 8** explicitly requested `overrides.feature_code_sha256={"$delete":true}` from `t009`. The materialized accepted recipe contains neither executable source, code hash nor stale request. The effective diff removes the code hash and changes the semantic fingerprint to `42c181d93c7e3db4`, exactly the already-executed no-code `t005` recipe. The engine correctly rejected `builtin_duplicate` without another fit. This is live coverage of atomic materialization and duplicate prevention; it is not the old pseudo-deletion defect and does not add a no-code worker execution.
4. **Call 9** deliberately selected `t009` again, retained its exact code, and changed only class weighting 0.5 → 0.75. It cited the negative ablation and explicitly declined to attribute benefit to the inherited code. The actual child `t014_99479a8a` completed but lost 0.0099464300 against `t009` on the primary split.

The engine's builtin search also continued mutating code-bearing recipes. Explicit event order records 36 later code-bearing primary completions after ablation completion: 35 builtin descendants and the one direct LLM child from call 9. Including `t009`, 37 primary recipes contain/apply the code. This chronology is taken from completion events, not inferred from inherited proposal-call IDs.

No repeated primary semantic fingerprint was executed. The single on duplicate rejection is the correctly reconstructed no-code baseline. Failed ablation is diagnostic evidence; it is not an automatic ban on all descendants. In particular, its result for the locked `t009` recipe does not prove that the code harms `t031`/`t032` with different settings. Conversely, no fresh matched secondary comparison established a benefit for the code in those selected recipes.

## Inspection delivery and remaining analysis limits

`research_001` requested `service`, `dur` and `spkts`, using deterministic 4,096-row feature-only samples per split, no labels and no model training. The saved tool result includes all three features, categorical counts and numeric distributions. **The actual bounded contexts for calls 6–10 contain only `service`.** They explicitly list `dur`/`spkts` in `omitted_features`, set `details_truncated`, and retain a valid full-report hash. Delivered service counts/scalars match the saved tool result, and the raw-representation/no-training flags remain present. Thus the numeric histograms were computed and saved but were not delivered to these LLM calls.

The on final review cited 15 inspection facts accurately and limited its interpretation to a sampled feature-distribution difference, with no claim that this proves target shift or improves macro F1. No `inspect_errors`, exact-code paging or fitted-transform tool/configuration was requested in this pair, so their live behavior is not covered here.

One free-form attribution remains ambiguous. The review first identifies `t014` versus `t009` and its same-split parent delta, then says: **"because several feature settings and class_weight_power changed together"**. For that explicitly named edge, the saved effective diff contains **only `class_weight_power` 0.5 → 0.75**; code and structured features are unchanged. The word *combined* could instead describe the accumulated code-plus-weight recipe relative to earlier `t005`; that broader comparison does include both code and weighting, but the review does not clearly switch its reference. It does not name nonexistent category/log/ratio operations, so this audit does not attribute those claims to it. The final payload supplies the exact child recipe and protected parent score/delta, but lacks the explicit complete parent diff for this latest LLM trial. The negative outcome is correctly recognized; the explanation of multiple simultaneous changes is unsupported for the named parent edge and unclear for the wider lineage. Passing 32 review citations does not resolve that ambiguity.

## Off: LLM control behavior

Off is a live LLM control, not a no-LLM baseline. Its generated feature trial lost 0.0088727442 against its parent; it was the only off primary recipe with generated code. Subsequent actual LLM trials tested stronger XGBoost weighting, categorical interactions, stronger HistGB weighting, and seven pairwise features. Only the final pairwise trial improved its own primary parent; no secondary tool call was requested. The final review distinguished this alternative model from independent confirmation, and acknowledged that its exact parent score was absent from the final payload.

The chosen off ensemble has three builtin members (`t058` 0.81, `t035` 0.10, `t005` 0.09) and no LLM ancestor or executable generated code. This selection history does not establish the comparative quality of the complete arms before outer evaluation.

## Refit: two selected models, not a dropped third

On `refit_plan.json` originally requests and plans exactly `t031_3e6c66fe` and `t032_d4aa743c`. Both complete and are published at weights **0.8/0.2**; `budget_excluded` and `incomplete_trial_ids` are empty. All three off planned members likewise complete. Each full refit uses all 74,509 training rows and zero validation rows. Requested/actual fixed iteration counts match: off 324/400/361; on 25/39. No cooperative deadline was reached.

The refit guard rejected two incomplete-member publications in off and one in on because those subsets lowered saved inner utility; complete selections were subsequently published. These are guard successes, not dropped final models.

Both on selected records have builtin origin but descend through `t009` and retain the same generated-code identity. Their combined **recipe-ancestry weight and actual generated-code weight are 1.0**; direct LLM and fitted-transform weights are zero. The final review preserves failed ablation and lack of independent confirmation. It does not explicitly perform a fresh ablation of these selected descendants, so their code contribution remains unresolved.

## Audit artifacts and boundaries

`toolkit_behavior.json/.md` provide the current schema-3 audit. `case_details.json` adds immutable input hashes, actual worker flags, exact parent diffs, accepted raw/materialized proposals, explicit post-ablation completion order, refit plans and payload/inspection integrity checks. `collect_inner_details.py` is the JSON-only supplementary extractor.

The old incomplete V19 study is not pooled with this revision. No outside labels or metrics were used to select, alter, rerun or assess these completed attempts. This one-seed inner audit establishes execution and evidence-delivery behavior, not SOTA, Kaggle Grandmaster ability, a causal toolkit benefit or hackathon points.
