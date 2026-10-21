# Exact v7/v17 regression pipeline review

The reported platform zero did **not** reproduce as a regression pipeline failure in the two completed local offline controls. The cause of the platform result remains unknown. Both exact archives used the full supplied regression inputs; no official test labels were read, and this reviewer made no model fits or production/archive edits.

| Control | Trials successful/attempted | Best single inner RMSE | Selected inner RMSE | Full refits | Runtime |
|---|---:|---:|---:|---:|---:|
| v7 default, LLM off | 33/36 | 36.516343 | 36.342087 | 3/3 | 186.596s |
| v17 default, LLM off | 46/46 | 35.735432 | 35.093770 | 3/3 | 223.254s |

These scores use period5 from the supplied training data. They are neither hidden-test metrics nor platform points. Both final CSVs have 22449 rows, matching IDs/order and finite predictions. Both runs exit 0. All six refits use 53308 training/target rows and zero validation rows. v17 verifies requested counts 357/110/28 exactly.

## Findings grounded in exact archives

- Data loading is identical: 53308×62 train, 22449×62 test; X, test and y hashes match. Both choose Year_Factor cutoff 5, train 35000 / validation 18308, split hash `bb0fc5b1132d536325ec5ed0`.
- `frankenml_features.py` is byte-identical. Old temporal-history features match for both inner-training and full-training preprocessing of official test rows. Target none/log1p round trips match.
- Eight common successful baseline recipes have exactly equal inner RMSE and best iteration. The three common CatBoost recipes fail only in local v7 because its sandbox denies `/proc/self/statm`; v17 trains them. This changes search and prevents a clean attribution to one new algorithm.
- The old entity key is floor_area/building_class/State_Factor/facility_type. v17 additionally tests the training-derived stable year_built refinement, residual last-mean models and Fair residual loss: 7 history drafts versus 2. There is no hard-coded dataset identifier in that discovery rule.
- Residual offset addition, direct prediction versus `predict_bundle`, and pickle restoration agree on full original test inputs with a synthetic zero estimator. Values are finite. This tests transformation plumbing, not model quality.
- Full-fit old-key cold coverage is 19.983% versus 42.617% without period5 training history; refined-key values 20.901% and 43.949%. Missing full refits could matter materially, but neither completed control exhibits that failure.
- Final v17 uses 72% refined-history log-target LightGBM, 18% residual CatBoost and 10% ordinary XGBoost. The stronger final inner blend is not proof of superior hidden-test generalization.

## Search and refit interpretation

The parent's 90-second snapshot showed 36.927 versus 40.583. At 22 trials this was 36.779 versus 36.800, and final v17 is stronger on the same inner split. The snapshot therefore describes search order, not a lasting regression failure. Defaults differ: v7 has 36 trials/legacy loop; v17 has 72/adaptive. Additional history drafts shift subsequent recipes by 5 indices. Semantic deduplication and changed parent selection further alter the trajectory.

v7 progressively mixes full-refit and inner-model predictions. v17 publishes only completed full-refit subsets, renormalizing weights if needed. This behavior deserves explicit deadline tests, but here all selected members finish and v17 reports no excluded/incomplete refits.

## What remains unproved

No platform logs, hidden answers, organizer-model run or hidden task schema are available. These controls cannot determine whether the zero arose from hidden-task incompatibility, organizer runtime/provider behavior or hidden quality. They also do not establish 30+ points or identify the causal effect of one new feature.

The next useful controls are an organizer-like launch with captured provenance and, only if pipeline concerns remain, the same predeclared recipes replayed through both archives on an already exposed training split. A common fixed queue can separately isolate executor behavior from search; keep that diagnostic harness separate from submission archives. No hidden-score-based tuning is justified.

Exact archive hashes, source/input checks, recipes, completed runtime/refit evidence and evidence-file hashes are recorded in `regression_pipeline_review.json`.
