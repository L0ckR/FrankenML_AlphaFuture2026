# Regression experiments, 21 October 2026

The new generic candidates learn a correction to the latest strictly earlier entity target. Entity keys can additionally include a numeric attribute discovered to remain stable across repeated observations. Original history models remain available; the runtime selects all candidates using its validation split. No public-task column names or trained models were added to the submission.

## Protocol

Only `official/regression/participants/train.csv` was used. Discovery trained on periods 1–3 (22,054 rows), selected hyperparameters and iteration counts on period 4 (12,946 rows), and compared 25 candidates. Period 5 (18,308 rows) was then opened once for confirmation. Confirmation trained on periods 1–4 (35,000 rows) using the already selected iteration counts, without early stopping on period 5. Original test targets are unavailable and were never used. Each fit used at most four CPU threads.

| Candidate | Development RMSE, period 4 ↓ | Heldout RMSE, period 5 ↓ |
| --- | ---: | ---: |
| Original history LightGBM | 34.936928 | 44.476945 |
| Original history CatBoost | 35.199880 | 44.297121 |
| Refined-key residual LightGBM | 31.744207 | 43.958459 |
| Refined-key residual CatBoost | 31.655842 | 44.107981 |
| Original history CatBoost, depth 8 | 35.012186 | 46.352389 |
| Fixed development-selected blend: 75% refined residual CatBoost + 25% history CatBoost depth 8 | 30.690238 | 43.684247 |

The large development gain did not produce a comparably large heldout gain. Both individual residual candidates improved their same-family history baseline modestly. The fixed blend's confirmation result was almost identical to an equal blend of the two original history models (43.689532). This does not establish a large independent quality improvement and is not a Boosters score. The different state distribution in period 5 is visible in input features and may limit transfer from period 4.

An equal blend of the two residual models scored 43.139985 on period 5, but it was inspected after opening that holdout and is exploratory. It was not selected as a fixed production ensemble.

## Evidence and replay

Exact scores, iterations and timing are in `discovery.json` and `confirm.json`; the corresponding prediction arrays are named `<phase>_<candidate>.npy`. `summary.json` records the protocol, environment and fixed blend. `discovery.log`, `discovery2.log` and `confirm.log` preserve execution output. Candidate names beginning with `resid_` in the original result JSON used the external residual probe implemented in the research script; those older records show the post-transformation model configuration, while the script records the complete feature transformation.

Replay into a separate directory, preserving original measurements:

```bash
.venv/bin/python scripts/research_regression.py --phase discovery --output /tmp/frankenml-regression-replay
.venv/bin/python scripts/research_regression.py --phase confirm --only history_lgb,history_cat,resid_key_refined_lgb,resid_key_refined_cat,history_cat8 --output /tmp/frankenml-regression-replay
.venv/bin/python -m unittest discover -s tests -p test_history_v8.py -v
```

Six regression tests passed. They check exclusion of same-period and future labels, feature-name collisions, label-independent key discovery, equivalence with manual residual training, restoration of the baseline exactly once after full-data fitting and pickle round trips, and rejection of unsupported target-transform/metric combinations. An additional direct audit verified constant-feature RMSE and MAE predictions, cold-start entities and missing timestamps. A missing timestamp or unseen entity contributes a zero historical offset and falls back to the trained correction. RMSE and MAE retain their exact original-scale values after subtracting the same per-row historical offset from prediction and target; R² and nonlinear target transformations are rejected for these residual candidates.

No source defects were found in the final independent audit. Historical feature construction continues to use the existing worker deadline and process boundary; residual prediction adds only aligned array arithmetic. Worker metadata records the baseline, strictly-earlier-period rule, training row counts, feature time and total elapsed time.

## Subsequent end-to-end failure and diagnostic investigation

The first complete v8 search selected a new compound mutation (historical residual CatBoost with both category interactions and frequency encoding). Its full refit caused the overall outer RMSE to worsen from 45.0846 for v7 to 56.1811 for this v8 candidate. Consequently, the modest standalone improvement above must not be presented as an end-to-end improvement. Period 5 is now a diagnostic dataset and cannot serve as an untouched test for further changes.

The failing CatBoost member scored 30.781818 on inner period 4 but 67.252879 after refitting on periods 1–4 and predicting period 5. Its seed, thread count and selected iteration count were consistent across trial and refit. Loading the saved model and recomputing predictions reproduced the stored predictions exactly (maximum absolute difference 0). Rows containing unseen categories all had historical offset zero, ruling out an accidental duplicate baseline addition. The failure was concentrated in a new state category: its mean prediction rose from 112.02 before refitting to 175.73 after refitting, while the diagnostic target mean was 53.48. Feature contributions implicated frequency-encoded categorical crosses together with the model's cold-start behavior.

A separate ablation used **only development periods 1–4**, fixing the same 435 iterations in all variants:

| Residual CatBoost features | Periods 1–2 → 3 RMSE | Novel-category rows in period 3 RMSE | Periods 1–3 → 4 RMSE |
| --- | ---: | ---: | ---: |
| Both interactions and frequency | 55.976939 | 105.187369 | 30.781818 |
| Interactions only | 49.940879 | 81.633816 | 31.117412 |
| Frequency only | 49.210950 | 82.080903 | 31.170921 |
| Neither | 49.427482 | 81.083404 | 31.642683 |

This supports treating the compound mutation as unstable across temporal splits; the individual feature changes preserve most of its latest-period validation benefit. The recommended small change is to evaluate category interactions and frequencies independently for temporal residual candidates and avoid automatically combining them without validation across more than one period. That recommendation is based on development-only temporal ablations, but any later period-5 evaluation remains diagnostic because its results have already been inspected.

Evidence: `frequency_ablation.json`, `diagnose_frequency.py`, `diagnose_frequency.log`, and the complete run under `../benchmarks/v8_candidate/regression/`. No runtime source was changed during this investigation.

The built-in mutation fix was subsequently implemented in `src/frankenml_search.py`: residual history branches now try frequency features and category interactions separately, remove the opposite feature's inherited flags (including the `frequency_encoding` alias), and apply the same rule to automatic cross-branch transfers. Nonresidual recipes and explicit LLM proposals retain their prior behavior. Eight history/residual tests and eight runtime tests passed after this change. Its performance must be evaluated by the parent end-to-end rerun; the ablation does not itself prove the final ensemble's quality.
