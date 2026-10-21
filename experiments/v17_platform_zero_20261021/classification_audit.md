# Classification audit: exact v7 flat ZIP versus exact v17 flat ZIP

The reported successful platform run with 0 points and about 1024 seconds has no available platform logs. This audit does **not** establish its cause. It does establish a concrete v17 finalization path that can replace a substantially better trained checkpoint with a much worse fully refitted model while still producing a valid CSV. Parsing, class mapping, validation indices and CSV formatting agree exactly between the two archives on the complete supplied classification inputs.

The original ZIPs were not modified. The initial archive comparison was read-only with respect to production source; a subsequent authorized correction to current v18 is described separately below. No model was fitted, no API was called, and no external/hidden labels were opened for this audit. Inputs were the supplied official training labels and feature-only test CSV, plus entirely synthetic prediction arrays for the refit control-flow reproduction. Archived Python modules were extracted into separate temporary directories before import.

**Exact artifacts**

| Archive | SHA256 |
|---|---|
| `submissions/frankenml_solution_v7_flat.zip` | `fcd4f214025559640117dbdf200c1ee5fd11aca23e7ab1358e810931d2193a35` |
| `submissions/frankenml_solution_v17_flat.zip` | `969dc9d68767cdb3f7f5eda2a69f431b7facfd7aaf1fce8adea7e501b0e66210` |

`solution.py`, `frankenml_paths.py`, `frankenml_features.py` and `requirements.txt` are byte-identical in these archives. The classification probability alignment in `_predict_transformed`, label serialization in `write_submission`, and class-prior postprocessing algorithm are unchanged in their classification behavior. The v17 metrics module adds other task routes without changing the Macro F1 calculation.

**Full official input probe, without training**

Both archived implementations ran `load_task(official/classification_task.md)`, `make_split(seed=2026)` and `write_submission` with synthetic one-hot probabilities cycling across the known classes. The output was written only to a temporary directory. The two result JSONs differ only in `version` and the intended configuration defaults.

| Check | v7 and v17 result |
|---|---|
| Task / metric / target | `classification` / `macro_f1` / `attack_cat` |
| Training / test feature shape | 87,670 × 42 / 41,166 × 42 |
| Identifier / output columns | `id` / exactly `id,attack_cat` |
| Output contract | String class labels; no probability columns |
| Feature names and dtypes | Identical, including categorical `proto`, `service`, `state` |
| Text route | No columns detected as free text in either version |
| Validation | `stratified_group`, 69,873 fit rows and 17,797 validation rows |
| Exact-feature duplicate overlap | Zero in both versions |
| Missing classes in either partition | None |
| Training label encoding SHA256 | `c04edd2e35833febe682ee3d2b2b1b319eee6e549e9980566a1f4ef17a331028` |
| Validation indices SHA256 | `43f661b912363c2d17aef985c0b5695eaac194daa92c5d091a5bbf6d674f8985` |
| Synthetic output mapping / row order | Correct for all 41,166 rows in both versions |
| Synthetic CSV SHA256 | `d7711cb3168e49d943fe649f97af24148b73c09da747b4af3c87a90e3436efc4` |

Both class vocabularies, in exact encoded order: `Analysis`, `Backdoor`, `DoS`, `Exploits`, `Fuzzers`, `Generic`, `Normal`, `Reconnaissance`, `Shellcode`, `Worms`.

The official task description does not trigger the v17 anomaly/clustering/ranking route recognizers. The original split is already based on exact-feature groups in v7; this was not newly introduced in v17. The rarest class has 48 fit and 17 validation rows in both versions, so high variance in rare-class selection is a shared limitation rather than a newly discovered parsing regression.

Evidence: [v7 parse probe](classification_v7_parse_probe.json), [v17 parse probe](classification_v17_parse_probe.json). The probe saves full feature/dtype lists and both index hashes.

**Concrete risk: complete-only refit can downgrade the published model**

In archived v17 `frankenml_engine.py:949`, `finalize()` estimates each member's full-fit cost, enumerates affordable subsets/single models if the selected blend is unaffordable, and calls `publish()` after a complete member succeeds. The replacement is compared only with other affordable alternatives. There is no minimum quality requirement relative to the already materialized trained checkpoint. `publish()` recomputes the old inner predictions of the remaining members and can record a lower score, but still overwrites the CSV. If membership changes, it additionally resets postprocessing to identity (`:1023`).

Archived v7 instead retains the validation-trained predictions of an ensemble member when that member's full refit fails, replacing other members as their refits succeed. Its provenance identifies which fits were full; it does not require every final member to be fully refitted. V17 makes that provenance more restrictive, but also changes which predictions are published.

The synthetic reproduction uses ten balanced classes, two supplied probability matrices and mocked worker statuses. It trains nothing and uses no official test targets:

| Input / outcome | v7 | v17 |
|---|---|---|
| Available time | 60 seconds | 60 seconds |
| Expensive member | CatBoost, measured cost 100 seconds, supplied inner F1 = 1 | Same |
| Cheap member | LightGBM, measured cost 5 seconds, supplied inner F1 = 0 | Same |
| Initial selected blend | Weights 0.7 / 0.3, supplied inner F1 = 1 | Same |
| Mock worker behavior | Expensive full fit times out; cheap full fit succeeds | Same statuses available |
| Actual refit requests | Expensive, then cheap | Cheap only; expensive excluded by budget |
| Published members | Both, preserving the expensive member's prior predictions | Cheap member only |
| Macro F1 of the synthetic published predictions | 1.0 | 0.0 |
| Recorded score accompanying the published CSV | 1.0 | 0.0 |

Evidence: [v7 refit probe](classification_v7_refit_probe.json), [v17 refit probe](classification_v17_refit_probe.json). The mocked clock deliberately remains fixed to isolate selection/publication logic; these are control-flow results, not measured training times or estimates of platform quality.

This is a demonstrated dangerous behavior change and a possible mechanism for a successful but poor submission. It is **not evidence that this branch ran on the platform**, nor that the platform's points equal raw Macro F1. A new measured reproduction must inspect `refit_plan.json` (`budget_excluded`, `published_trial_ids`), `selection.json` (`pre_refit_score`, `score`, `refit_selection`, `postprocess`) and actual runtime/provenance before attributing the reported zero.

**Subsequent current-v18 correction and independent synthetic checks**

After the reproduction was reported, the root agent added a publication guard to current v18. It compares the proposed completed subset with the currently published selection using saved inner predictions, rejects a worse replacement, keeps the existing CSV and its provenance, and records `refit_plan.rejected_publications`. Completed fits remain available as evidence. If no acceptable full-refit selection was published, the selection explicitly reports `refit_selection.complete = false`.

The separate [test_refit_quality_guard_v18.py](../../tests/test_refit_quality_guard_v18.py) has seven passing synthetic tests:

1. The ten-class F1 1→0 affordable-subset reproduction now retains the original CSV, provenance and stored prediction hashes.
2. A regression subset with worse RMSE likewise cannot replace the lower-RMSE checkpoint.
3. A weaker partial refit followed by another member's timeout leaves the stronger original blend intact.
4. If both original members finish, the complete blend can publish after its weaker intermediate subset was rejected.
5. The guard uses saved inner predictions, not the full-refit test outputs or any unavailable test labels. A successful refit of the same member set is allowed.
6. For label-free anomaly detection, a timed-out anchor cannot turn the original 75% anchor / 25% LLM blend into 100% LLM predictions. The original weights and artifact hashes remain unchanged; the completed LLM fit is retained as evidence, and full-refit completion is false.
7. A cheaper clustering alternative cannot inherit the selected model's geometry score. Its different member set is rejected without inventing a quality comparison or overwriting the checkpoint.

The last two tests exercise the same publication safeguard for tasks without supervised validation targets: changed membership requires a new quality confirmation that finalization does not provide, so the original selection is retained. They make no claim about unseen anomaly or clustering quality.

Command: `.venv/bin/python -m unittest discover -s tests -p test_refit_quality_guard_v18.py -v` — **7 tests passed** (0.416 seconds). These checks validate the publication rule; they do not measure new model quality or establish why the platform awarded zero points. Both archived ZIPs retain their original bytes, and their reproduction results above are unchanged.

**Other relevant behavior changes, without a demonstrated catastrophic result**

- Defaults switch from 36 trials with `legacy` LLM scheduling to 72 trials with `adaptive` scheduling. Time budget remains 10,620 seconds, per-trial limit 720 seconds, eight threads, three ensemble members and refit enabled. Thus a short successful run is not proof that the configured budget was exhausted: the search can terminate on `search_exhausted` before its trial/time caps.
- V17 adds a conditional-domain-weighting classification draft. It uses source/target features to estimate density ratios, then preserves each training class's total weight. It neither reads test targets nor changes target encoding. Its additional fits and timing-dependent gates can change selected recipes. No domain classifier was fitted in this audit.
- The observed full-input categorical shift is identical in both profiles: `state` has unseen-test fraction approximately 0.000072876, while `proto` and `service` have zero unseen fraction. V17's compound-history support guard therefore evaluates false on these inputs, but its history interaction restrictions apply to historical residual regression, not this classification task.
- V17 adds a family-diverse final candidate pool and recursive ancestry checks for the pure built-in pool. It can therefore select different members even when the same models were trained. These alternatives are ranked on reused inner validation; they do not establish better performance under the official train/test shift.
- V17's refit reserve covers all selectable pools and scales inner training rows to full rows; unlike v7 it is not capped at 40% of the run. This is defensible budget accounting, but can stop search earlier after an expensive fit and can activate the affordable-subset behavior above.
- V17 checks both full training-row coverage and completed requested iterations before counting a refit as complete, with an explicit LightGBM natural-convergence exception. Failed/incomplete refits can consequently remove members that v7 would have retained from their prior predictions.

**Reproduction commands**

Run from the repository root using the existing environment. These scripts extract their specified exact ZIP to a temporary folder; they never import production `src` and never fit models.

```bash
.venv/bin/python experiments/v17_platform_zero_20261021/classification_input_probe.py v7
.venv/bin/python experiments/v17_platform_zero_20261021/classification_input_probe.py v17
.venv/bin/python experiments/v17_platform_zero_20261021/classification_refit_probe.py v7
.venv/bin/python experiments/v17_platform_zero_20261021/classification_refit_probe.py v17
```

The read-only archive/input findings rule out several local interface hypotheses for the original task. They do not rule out platform-specific environment differences, a different evaluated task set, an unknown scoring transform, or actual model-quality failures. Without platform logs the cause of the reported zero remains unconfirmed.
