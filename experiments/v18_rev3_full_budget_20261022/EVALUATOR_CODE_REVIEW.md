# Read-only evaluator audit, 2026-10-22

**Verdict: no blocking correctness issue found for the six frozen case contracts.** This is a code/metadata and synthetic-test review, not an outer evaluation or a statement that twelve runs have finished. Production, runner, adapter, plan and inputs were not modified. No real evaluator NPZ, prediction CSV or real data array was opened; no models/API calls ran. `evaluate` was not called, including in the selected synthetic tests.

## Metric and output contracts

| Primary metric | Adaptive utility gain | Checked semantics |
| --- | --- | --- |
| RMSE | offline − adaptive | Original-scale square root of mean squared error; finite outputs; no clipping/transformation in evaluator. |
| Macro F1 | adaptive − offline | Original string class labels; fixed declared vocabulary including absent classes; `zero_division=0`. |
| ROC AUC | adaptive − offline | One finite probability in [0,1] for the explicit positive class. Shoppers metadata declares 1; preparation source converts the original Boolean Revenue to integer 0/1. Evaluator also checks the truth vocabulary. |
| Adjusted Rand | adaptive − offline | `adjusted_rand_score`, invariant to cluster-label permutation; output must be integer IDs in 0..9. External ARI is separate from the agent's unsupervised silhouette selection criterion. |

The adapter validates exactly these four task/metric pairs. Its CSV checks bind column names/order, row count, complete declared IDs/order, sample alignment, output domain and absence of the supervised target from test. All current cases declare one ID column; the evaluator's final answer-order check uses that first ID. This review does not certify a future composite-ID protocol or additional metrics.

## Barrier and failure preservation

`run_v18_full_budget.evaluate` calls `verify` then `completed` before creating the exclusive evaluation lock and before the first `np.load`. `completed` requires all twelve planned case/mode origins, matching launch settings/CPU partitions, prediction hashes and adapter receipts bound to actual result/receipt bytes. Missing or altered completion evidence blocks every label load. The unused legacy third mode is explicitly excluded; old controls are not reused.

A completed failed run may have a null prediction hash. It still enters the comparison: absent/malformed predictions produce an error and empty metrics; a valid prediction from a run that failed another check retains its score while `passed` remains false. A missing receipt from a prelaunch failure or interrupted harness is not a completed failed run and blocks evaluation rather than being silently dropped. Case-level label-loading errors are retained for both modes. An evaluation interruption leaves its exclusive lock/progress; the runner does not silently restart scoring.

`quality_gain_required=False` is intentional: equal or worse quality does not invalidate an otherwise valid comparison. Conversely, a favorable score does not erase a failed execution/refit/provenance/resource check. Absolute/relative deltas are computed whenever both scores exist, including technically failed modes, so a final report must carry their failure status alongside those deltas. Prefer absolute ARI differences; the stored ratio to `abs(offline)` is unstable near zero and is not a meaningful general percentage improvement for negative ARI.

## Evidence and interpretation limits

Four `AdapterTests` plus ten existing protocol tests that do not invoke evaluation passed: **14 tests, 1.315 seconds**. Coverage includes AUC direction/domain, ARI permutation invariance/domain, absent-class F1, research arithmetic/provenance, freeze/seals, missing/tampered receipts, runtime gates, dispatch restrictions, failed completion sealing, CSV validation and pair scheduling. `full.evaluate` was replaced with a forbidden-call mock throughout and was called zero times. Evaluation-specific tests were read, not rerun. This is not a full test-suite result or verification of actual outer scores.

The plan and generated comparison explicitly preserve `independent_references=False`, diagnostic exposure of the original two cases, one fixed seed, and the absence of SOTA/Kaggle Grandmaster/Boosters-point claims. The control is the same archive without LLM; it is not an independent strong solution. This series can measure its paired mode difference, not establish a best-known result, statistical significance, or causal value of an individual LLM decision.

All six sealed runner dependencies match their recorded hashes. Relevant reviewed artifacts:

| Artifact | SHA256 |
| --- | --- |
| `comparison_plan.json` | `5602457573c3283f19bc275cd676b76f10321b08f586f2f08f6607c363cf9918` |
| `protocol.json` | `0af85c119de975038856c46621d043024997513f2fcaca351931a654bd51ecd0` |
| `scripts/run_v18_full_budget.py` | `c457809f097e56d891d66204239767eb7d46aafb4c4139235e166f5c69ee5008` |
| `scripts/v18_benchmark_adapter.py` | `a9778c611b57b9b9e08e1a52090edd937abe4a025295dfac1cf2aeac131c4bf3` |
| `scripts/run_v16_provider_followup.py` | `886e684a1b6ef503bff0106aa3296997b3bbb8d95e507c329585c2c337067439` |
| `scripts/run_v16_transfer.py` | `54acc386a36144e12abca3d2952f482c7ade24b59245a9e8da7b1a3a65124758` |
| `scripts/run_external_benchmark.py` | `31652a086fba1cbf978e2a353b0941771327a336176935e9c007e833d4d2944d` |
| `tests/test_v18_full_budget.py` | `442c21fda071513d665e368d2acd05c464d313c3a4f6866b26e3c4cc7177217d` |
