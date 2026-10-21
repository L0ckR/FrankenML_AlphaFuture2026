# Original regression: transferable history tools, v16

The original task is almost certainly a transformed WiDS Datathon 2022 dataset. The target, building fields, 62 input features and 75,757 total rows agree; our 53,308 training rows cover periods 1–5 and the 22,449 test rows cover period 6. Temperatures have been converted to Celsius. This is provenance inference from schemas and counts, not a row-by-row match against downloaded original labels. Only the supplied local training targets were used. External data tables, test labels and additional training rows were not obtained.

All periods used below were already exposed during v8–v10 development. **These are development diagnostics, not unseen validation and not a Boosters score.** No original test targets are available. A 38.121 RMSE in the first exploratory batch used early stopping on period 5 and is deliberately not the headline result.

## Public solutions checked

- [Official WiDS 2022 winners](https://www.widsworldwide.org/get-inspired/blog/wids-datathon-impact-2022/) identify ZUJM, Dihydrogen Oxide and Gradient Boosted Math Ladies as the first three teams. I did not find reproducible winning code for these three teams in the searched accessible sources, so no claim of having reproduced the best solution is made.
- [Imputers repository](https://github.com/nd265/wids-2022-datathon) reports 16th place and competition RMSE 19.425. Its [notebook](https://github.com/nd265/wids-2022-datathon/blob/main/src/wids-2022-datathon-imputers.ipynb) uses a building composite identifier, target encodings, weather PCA, iterative imputation and a four-family ensemble. Audit found target encodings calculated before the validation split, so its internal CV includes validation targets. It also removes a named state and uses GPU models with 5,000 iterations. We do not port those data-specific exclusions or unsafe validation. Its Kaggle score belongs to a different test and is not directly comparable with our period-5 RMSE. Source SHA is retained in `sources/imputers_metadata.json`; source was inspected, not executed.
- [Leonie's 112th-place writeup](https://www.kaggle.com/competitions/widsdatathon2022/writeups/leonie-solution-writeup) describes composite building identity, model-based imputation, categorical combinations, target statistics and temporal/group validation. The transferable principle is representing repeated entities while fitting every supervised transformation inside the proper training boundary.
- [Organizer's modeling tutorial](https://www.widsworldwide.org/get-inspired/blog/a-beginners-tutorial-for-the-wids-datathon-2022-challenge/) emphasizes both cross-sectional and temporal structure. The original hackathon description additionally states that same-year weather is available at prediction time; it is legitimate input here.

These sources motivate hypotheses; their reported scores are not substituted for measurements on this task.

## Development experiments

First batch: 33 actual fits, 11 configurations on each of periods 3, 4 and 5, up to four CPU threads. Details and all failures of quality are retained in `results.json`, `gates.json` and `run.log`. Separate models for entities with/without history and pruning contextual/weather columns generally worsened results. They were not adopted.

Second batch: 30 actual fits, isolating historical covariates from target trends. Parameters and iteration counts selected on period 4 were held fixed when refitting periods 1–4 and predicting period 5. No period-5 early stopping in this second batch. The first batch had already inspected period-5 labels, and the split had been exposed in prior releases, so this procedure still does not produce an independent test.

The baseline already learns residual corrections to the last strictly earlier entity target. `lag1` selects one numeric covariate by absolute training Spearman correlation, excludes entity/time columns, and adds previous-period mean, difference, relative difference and missingness. `trend` adds elapsed time and the difference/slope between the two last known entity targets. `both` combines them. No dataset names or column names are encoded in these operations.

| Model and features | Period 3 RMSE ↓ | Period 4 RMSE ↓ | Period 5 fixed-refit RMSE ↓ |
| --- | ---: | ---: | ---: |
| CatBoost history baseline | 49.716596 | 32.157198 | 41.750572 |
| CatBoost + lag1 | 49.642086 | 32.209936 | 39.845101 |
| CatBoost + trend | 49.857391 | 31.761887 | **39.137146** |
| CatBoost + both | **49.159371** | **31.252861** | 40.092295 |
| Fair LightGBM history baseline | 47.835850 | 30.725766 | 43.411621 |
| Fair LightGBM + lag1 | 47.994939 | 30.693611 | **42.477352** |
| Fair LightGBM + trend | 47.571514 | 30.607437 | 44.064718 |
| Fair LightGBM + both | 47.597184 | **30.550034** | 45.566594 |

The trend variant improves the CatBoost diagnostic refit by 6.26%. However, the combined LightGBM variant improves on periods 3 and 4 but becomes worse on period 5. Adding more history indiscriminately is therefore unjustified. Four lag columns also failed to provide a consistent gain. The correct product outcome is an optional, inspectable tool with separate ablations, plus evidence across windows—not an unconditional replacement of every model.

Period 5 has 5,673 cold-history rows among 18,308 (31.0%); the official test has 20.9% cold-history rows based on features alone. Such changes in history coverage and category support must be included in the agent's diagnostics. The newly appearing state in period 5 makes it especially poor to equate one-period selection with reliable future performance.

## Tool implementation

`TemporalHistoryEncoder` now accepts `lag_columns` as an explicit list (at most four numeric columns) or `"auto"`, `lag_max_columns` (1–4, default 1), `include_time_gap`, and `include_target_trend`. Defaults remain off and preserve the existing five history features. The transformation uses only the preceding fitted entity-period; duplicate rows in a period are aggregated together, without reading their own or same-period targets. Cold or unavailable lag/trend values remain NaN, with a previous-value missing flag. Generated names avoid input-column collisions. Metadata records the selected columns, training correlations, scales, flags and feature count.

Column selection and the relative-change normalization scale are fit on the whole model-training partition, like ordinary train-fitted preprocessing. The retrieved target/covariate values and target trends are strictly earlier than each query. Validation/test targets are never passed to fit. Thus the feature-value timing rule should not be confused with an assertion that even the preprocessing's training-distribution statistics are online estimates.

`encoder_replay.json` verifies that the new encoder's seven added features reproduce the research implementation exactly on both training and validation arrays. Tests cover same/future target exclusion, within-period aggregation, missing histories/timestamps, collision-safe names, automatic selection, serialized full-model prediction and restoration of residual baselines exactly once.

## General capabilities recommended

1. Inspect entity-history coverage, cold-start error and category-support drift by temporal window.
2. Expose past covariates and target trends separately, with explicit fitted-column provenance and automatic bounded selection as an option.
3. Compare one component at a time; retain unsuccessful variants and keep feature-code/transform lineage through refit.
4. Evaluate shortlisted changes on several chronological windows, while retaining the original raw-metric objective. Multiple development windows still do not guarantee performance after a new domain appears.
5. Audit public notebooks for target encoding before splitting and incompatible prediction-time information before borrowing their recipes.

Replay with `.venv/bin/python scripts/v16_regression_research.py` and `.venv/bin/python scripts/v16_regression_lag_ablation.py`, using fresh output directories to retain original measurements. These scripts use only packages from the original requirements. No production final-ensemble gain is claimed by this report; the parent agent's whole-agent comparison is a separate experiment.

## Whole-agent diagnostic: automatic draft expansion did not improve quality

A separate matched offline run of the complete agent used the exact previously exposed period-5 split, 1,800 seconds, up to 72 trials and four CPU threads. v15 obtained **41.085404 RMSE**, while the v16 development archive with three extra automatic history drafts obtained **41.914677** (+0.829273, worse). This supersedes any impression that the standalone improvements above automatically improve the full agent. Both final submissions passed provenance checks and completed three full-data refits. LLM was disabled in both runs, so this comparison does not evaluate whether an LLM can use the new tools successfully.

The failure is visible in the search records without consulting or tuning against individual outer labels:

- All 32 configurations appearing in both runs have exactly identical inner scores and selected iteration counts.
- None of the three new lag/trend candidates enters the final ensemble. Their inner RMSEs are 31.699772, 31.553311 and 31.263959.
- v15's best inner model, `t045_3f7c477f` (RMSE 30.388812), uses the existing Fair LightGBM history recipe with frequency/missingness features. v16 never visits that configuration; its best visited variant adds log-skew features and scores 30.597056.
- Ensemble inner RMSE also worsens: 29.743704 → 29.842570. The searches end with `search_exhausted` after 52 and 45 trials, with roughly 1,500 seconds remaining, rather than hitting the budget or trial limit.

The code builds mutations from the current top-five parents and shuffles mutation lists with a mutable random generator. Inserting initial drafts changes that parent pool and subsequent exploration, making this search-path sensitivity consistent with the recorded divergence. This audit does not isolate every possible source of timing-dependent exploration. It does rule out attributing the aggregate decline to selected new-history models, because their final weight is zero.

Recommendation: expose the new fitted transformations as explicit LLM tools and keep their experimental history, while preserving the established automatic draft queue until broader end-to-end evidence supports expanding it. This follows both the worsened inner outcome and the user's priority of improving the agent's research capabilities. It is not a rule keyed to this dataset or its outer labels. A separate future evaluation must assess the final configuration and live LLM decisions.

Machine-readable audit: `whole_agent_path_audit.json`. Source run results: `../baselines/v15_1800/regression/result.json` and `../baselines/v16_development_1800/regression/result.json`.
