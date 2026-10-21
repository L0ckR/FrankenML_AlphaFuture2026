# Partial classification behavior audit

Status: **interrupted_due_to_confirmed_generic_defects**. This is an interrupted development run, not a completed offline/adaptive quality comparison. Only saved inner JSON/JSONL and frozen source were read. No outer labels, prediction arrays, extra fits, API calls or tests were used by this audit. No benchmark inputs, frozen code or archives were changed.

At the saved snapshot, offline had 46 successful primary trials; adaptive had 17 attempted primary trials (15 successful, two worker errors), plus **8 separate successful secondary research fits**. Neither run reached the 72-primary cap. Research fits are additional development diagnostics on primary training rows and do not enter primary selection. Final review, full refit, guard outcome and final ancestry are **not observed as completed**; any selection in the JSON is only a live checkpoint.

## Comparable starting evidence

The first seven primary trials matched exactly across modes in effective recipes, semantic fingerprints, split hashes, scores and chosen iterations, before LLM intervention. The split hash was `11b56584629f2365560e79b6f6083320223b87d264f56edb01fd18528b5c38f8`. See `initial_prefix_comparability.json` for the timestamp and source hashes.

## Actual feedback chain

| Calls / trial | Evidence and action | Recorded outcome |
|---|---|---|
| 1–2 / t009_ff32452f | Coder added one row-wise log mean-payload asymmetry feature to exact XGBoost parent t005. Model parameters were preserved. | Feature executed/applied, 42→43 inputs; primary macro-F1 delta −0.0057866. |
| 3 / t010_f4a0da3c | The planner acknowledged the negative feature result, returned to clean t005 without its code, and changed only class_weight_power 0.5→1.0. | Primary delta −0.0164260; this was a controlled failed hypothesis, not a gain. |
| 4 / research_000 | Compare near-tied XGBoost t005 and HGB t008 on two additional training-only component holdouts. | Four fits; deltas +0.0063375/−0.0049539, mean +0.0006918, mixed. |
| 5 | Full research_000 reached request_context. | Provider TimeoutError after 180.1 seconds, usage unknown; delivery is not successful feedback. |
| 6 / research_001 | Successful response explicitly consumed mixed research_000 and requested HGB t012 versus parent t008 (weight 0.5→0.65). | Four fits; primary gain +0.0037501 was contradicted on both secondary folds, −0.0080751/−0.0068495, mean −0.0074623. t012 itself was a built-in trial. |
| 7 / t013_71ac06fd | Planner cited the negative secondary evidence, returned to t008, and proposed log_skew only. | Worker failed before a quality result: requested float max_features=1.0 became effective int 1, rejected by sklearn HistGB. |
| 8 / t014_bd9af6ee | Only the generic failure marker for t013 survived context compaction. Planner proposed weight 0.65→0.60 from t012. | The same normalization/type failure recurred. Different recipes, same uncommunicated actionable execution error. |

Both secondary audits excluded 14,822 primary validation rows and used only 59,687 primary training rows. Folds are correlated, reused development evidence; their sign consistency does not establish significance or unseen quality.

## Context and budget

All 8 recorded payload hashes passed. All 16 visible recipe observations matched the saved effective recipes exactly, and all 16 visible numeric weakest-class observations matched support, precision, recall and F1. In each case the compact subset had two classes out of ten; this is bounded diagnostic visibility, not complete coverage of every rare class.

These passing checks apply to records that survived packing. They **do not establish that the right records survived**: call 8 lost the latest failed recipe and specific InvalidParameterError. Its ledger retained t013/family histgb/failure worker_execution, but has_execution_error=false. The context also reported can_start_research=false, so actionable inline failure details mattered especially when inspect_trial was unaffordable.

There were eight API attempts: seven successful responses and one timeout. Observed successful completion tokens total 43410; timeout usage is unknown, not zero. Per-call review-reserve admission is recorded in the JSON, but the interrupted run provides no final-review completion or coverage demonstration. Structured citations passed for accepted proposals; free-form explanations and causal claims are not thereby verified.

## Confirmed defects and generic repair proposal

1. Typed execution parameters were not preserved: HGB requested max_features float1.0 reached its worker as int1. This stopped two valid intended experiments and is not evidence that their ML hypotheses were bad.
2. The compactor prioritizes two successful parent IDs over every other evidence row. In frozen frankenml_context.py lines293–296, the first non-parent row is repeatedly removed until two remain, before recipe omission. The latest failed recent row therefore loses its short error and exact recipe while the generic ledger marker survives.

Protect a bounded latest_execution_failure block independently of selected parents. Preserve failed trial ID, successful parent ID, family/status, error class and final message, type-aware requested/effective changes and both recipe hashes. Keep the exact failed recipe when affordable; otherwise mark it explicitly missing and retain a usable successful-parent route for the intended minimal change. Never represent an unsuccessful trial as an eligible successful override parent. Preserve this information when no research calls remain. Pressure tests should cover 8,000/18,000-character limits, large recipes, multiple tool results, consecutive failures and final review; they must check the final payload, not an intermediate compact record.

## Evidence and limits

`partial_behavior_audit.json` contains source artifact SHA-256 hashes, all visible-recipe/diagnostic checks, per-call status and usage, secondary evidence, checkpoint ancestry and partial refit fields. `failure_context_findings.json` preserves the specific call8 payload hash and source-line provenance. The earlier failure-note hashes refer to a live snapshot; final partial-audit hashes identify its later snapshot. No result here supports a Kaggle Grandmaster/SOTA claim, hidden-test improvement, or completed final-selection/refit success.
