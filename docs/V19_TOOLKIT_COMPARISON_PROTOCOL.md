# V19 toolkit comparison: preregistered execution design

**Execution amendment, before outer access:** the original V19 dispatcher was suspended before admitting either fresh case or either reference. A reproduced `np.int64` serialization error in classification diagnostics prevents the toolkit-enabled planner from reaching HTTP. Already running wrappers finish naturally; all original artifacts remain. This incomplete suite will not be evaluated. A separately reviewed corrected archive and new root will repeat all four pairs and both references under the unchanged design below. See [abort decision](../experiments/v19_toolkit_full_budget_20261022/technical_abort_decision.json), [independent amendment review](../experiments/v19_interface_fix/PROTOCOL_AMENDMENT_REVIEW.md) and [status report](LOCAL_V19_TOOLKIT_RESULTS.md). The frozen machine-readable original plan is not edited.

Historical freeze: the original candidate and execution plan remain in `experiments/v19_toolkit_full_budget_20261022`. Archive SHA256: `01fe8383623da0db0f213fcad726e9d93424f7156fa0f60c1251ab61f87fca2f`; plan SHA256: `419c5e44dd0ee2ae4f8f402518c978c82e27c83921eea9081e7be2716406f0cf`. That suite started on 2026-10-22 at 01:19:05 UTC after all twelve V18 rev3 receipts verified, and closed incomplete at 02:46:30 UTC. Its four admitted runs finished naturally; the fresh tasks and references never started. This original suite will not receive an outer score.

Corrected execution: V19 rev1 started a separate complete repetition at **02:46:31 UTC** in `experiments/v19_rev1_toolkit_full_budget_20261022`. Archive SHA256: `6cd14f55c8beaaadb21b7d63b8657c09152f953aa6e9c2d8e4fb03cee45385a4`; plan SHA256: `8a25aab3be8b3f2c9e61ae6170d60dbd46e4ba0b0e09bbb20027c844fd0ffd45`. It passed 720 tests and fresh extraction/import checks before freeze. These checks do not establish quality. Inputs, settings, runners and reference recipes are unchanged; see the [new series report](LOCAL_V19_REV1_TOOLKIT_RESULTS.md) for execution status and measured results when available. The design below applies to both freezes, with no reuse of old fits.

## Fixed comparisons

The same V19 archive runs twice per case with live `minimax-m3.1-flash-free` through OpenCode Go. Both arms use 10,620 seconds, 72 primary iterations, 8 CPU threads, 26,000 MiB memory, 12 API calls, 64,000 aggregate observed output tokens, an 18,000-character context and seed `20261025`. The controlled child environment differs only in `FRANKEN_LLM_TOOLKIT=0` versus `1`. The equally sized CPU partitions are respectively `0-7` and `8-15`.

| Case | Scope | Declared metric | Independent reference |
|---|---|---|---|
| `original_regression` | Previously exposed period-5 development diagnostic | RMSE, lower is better | None |
| `original_classification_shift` | Previously exposed shift development diagnostic | Macro F1, higher is better | None |
| `appliances_energy` | New temporal transfer partition with 24-hour embargo | Original-scale RMSE | Fixed LightGBM/CatBoost mean with calendar features |
| `pricerunner_text` | New product/duplicate-component transfer partition | Macro F1 over all ten declared categories | Fixed word/character TF-IDF + merchant one-hot + LinearSVC |

Original input provenance comes from `experiments/v16_original/data_manifest.json`. New input provenance comes from `experiments/v19_holdout/data_manifest.json`, SHA256 `2fb9d01a21a1a0094b25de46bba8ef522b8e1f08a4a45e038f567b4b22f050c6`. The latter was sealed before any model outcome. Full source, novelty, license, component/split and input-byte hashes are recorded there and in `source_selection.md`.

The independent recipes and resource limits are fixed before any outcome by `scripts/run_v19_references.py`: 600 seconds and eight CPU threads per case, 26,000 MiB, no parameter search. The regression reference uses only a strict past inner split to set boosting iteration counts, then full refits. Text encoders fit only training rows. This is explicitly an unequal wall-budget comparison against plausible strong fixed baselines, not published SOTA reproduction. No benchmark-specific predictor is added to agent inputs.

## Execution and provenance

`scripts/run_v19_toolkit_comparison.py` creates one public `comparison_plan.json`, a combined unchanged-input manifest, two legacy executor protocols under `arms/toolkit_off` and `arms/toolkit_on`, and a reference plan. Archive, requirements, Python/runtime dependencies, runner/adapter sources, reference recipes, source manifests and task/evaluator binary hashes are sealed before runs. Hashing an evaluator file during integrity checks does not deserialize its labels.

The immutable `run_v16_transfer.run(mode='adaptive')` is reused in both arm roots. Its previous/offline compatibility slots are explicitly unused, and its legacy three-mode evaluation/completion functions are never called. The old executor clears `FRANKEN_*` variables when building a child environment. A small process-local `subprocess` proxy therefore injects the one trusted toolkit flag into the exact `taskset … solution.py task.md` launch. It preserves all other settings, does not change old executor files, and saves only controlled non-secret configuration. The V19 research adapter is bound process-locally and its file hash is part of the plan.

An arm completion receipt independently verifies:

- the unchanged legacy result, launch, prediction freeze and source/input hashes;
- actual wall/thread/memory/affinity and API budget fields;
- the planner summary and configuration event both identify live LLM and the expected toolkit flag;
- every saved trusted worker request and result uses the expected Boolean flag, including primary search, secondary fits and full refits;
- saved worker/configuration evidence hashes remain unchanged; orphan worker results fail verification.

A timed-out worker can have a request without a result. Its flag is still checked and its missing result remains visible; this is not counted as a successful fit. A completed failed run or reference is retained with failure information, including partial artifacts. A driver/supervisor termination without a completion receipt remains incomplete and blocks outer evaluation.

No automatic retry, overwrite, resume or source/recipe modification is supported. Each admitted run writes an exclusive start marker. The suite runs four pairs in case order, waits for each pair, then runs the two fixed references. It never evaluates between runs.

## Reproduction command sequence

The API profile stays local/private; do not include its key or contents in arguments, plans or logs. With that profile already present in the process environment:

Do not resume or evaluate the interrupted original suite. The following commands describe reproduction in a new root with a separately verified corrected archive.

```bash
.venv/bin/python scripts/run_v19_toolkit_comparison.py freeze \
  --original-manifest experiments/v16_original/data_manifest.json \
  --fresh-manifest experiments/v19_holdout/data_manifest.json \
  --archive /absolute/path/to/final_v19_flat.zip \
  --output-root /absolute/path/to/new_v19_comparison_root

.venv/bin/python scripts/run_v19_toolkit_comparison.py validate \
  --protocol /absolute/path/to/new_v19_comparison_root/comparison_plan.json

.venv/bin/python scripts/run_v19_toolkit_comparison.py suite \
  --protocol /absolute/path/to/new_v19_comparison_root/comparison_plan.json
```

Only the parent/evaluator may invoke the separate `evaluate` command after all eight agent and two reference completion receipts have independently verified. Evaluation first creates an exclusive `evaluation_started.json` marker, then loads each evaluator once, checks exact row IDs and schemas, and reports both arms and references, including every failure. Restarting evaluation after a partial or complete attempt is rejected. RMSE utility gains reverse the numeric difference; Macro F1 gains do not. An inner metric or selected LLM ancestry is never reported as an outer gain.

The barrier means all ten attempts are completed and frozen, not that they all passed. Technical gates, missing predictions and quality scores are reported separately. No positive quality gain is required for technical success. Source/seed/task/recipe selection does not follow these results.

## Verification and limitations

Eleven synthetic/mock orchestration tests pass. They cover no-table/no-label freeze, source/settings seals, toolkit-only environment injection without key persistence, primary/secondary/refit flags and orphan-result detection, missing-tenth-receipt barriers, altered evidence, retained failures/partial references, correct metric directions, one-shot evaluation and no retry after an admitted exception. Eight separate pure reference protocol tests passed earlier. These tests do not claim successful real reference training or live API behavior; those remain to be measured in the frozen suite.

Two original cases remain exposed development diagnostics. Two public transfer cases and one seed cannot establish statistical significance, Kaggle Grandmaster ability, SOTA or a Boosters score. The toolkit switch changes a bundle of inspection, evidence and transformation capabilities, so its difference does not identify which component caused a gain. API responses may vary; API time and secondary research fits consume the same agent wall budget. Token caps gate subsequent requests and cannot account precisely for unknown timed-out usage. Actual usage and early-stop reasons must be reviewed alongside scores.
