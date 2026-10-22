# V21 small-task comparison: initial plan

Status: **data prepared; execution protocol not frozen; no models, API requests or outer scores produced**. This is an isolated worktree proposal. The active V20 study, its source archives, inputs and runners are unchanged.

The four cases below were selected before model execution. Their IDs and aliases are absent from the 40 prior cases plus seven V20 cases listed in the existing V20 data manifest. This establishes local unused status only: these historical public datasets can appear in model pretraining.

## Fixed data

| Case | Original task and metric | Train / outer rows | Predictor columns | Fixed outer rule |
|---|---|---:|---:|---|
| `glass` | Six-class classification, Macro-F1 | 160 / 54 | 9 numeric | 25% of whole exact-predictor groups, seed 20261028 |
| `vehicle` | Four-class classification, Macro-F1 | 634 / 212 | 18 numeric | Same rule and seed |
| `auto_mpg` | Regression, RMSE in miles per gallon | 290 / 89 | 7 numeric/category + car-name text | Earlier model years 70–79 versus 80–82, with prior rows sharing future exact car names purged |
| `servo` | Regression, RMSE in original response units | 125 / 42 | 2 categorical + 2 numeric | Same exact-predictor group rule and seed |

Sources and attribution:

- [UCI Glass Identification, ID42](https://archive.ics.uci.edu/dataset/42/glass+identification): B. German (1987), [DOI](https://doi.org/10.24432/C5WW2P). The source ID is removed; original class labels are 1, 2, 3, 5, 6 and 7. Class 4 is absent in the original dataset. Training supports are respectively 50, 55, 15, 10, 7 and 23; one exact predictor group has two rows. Small rare classes constrain inner validation.
- [UCI Statlog Vehicle Silhouettes, ID149](https://archive.ics.uci.edu/dataset/149/statlog+vehicle+silhouettes): Pete Mowforth and Barry Shepherd, Turing Institute, Glasgow, [DOI](https://doi.org/10.24432/C5HG6N). All nine released `xa*.dat` files are concatenated in filename order. The site describes 946 original examples; `vehicle.doc` explains that 100 were withheld and 846 were distributed. Only those 846 supplied rows are used. Training labels bus/opel/saab/van have supports 167/157/169/141. Related views of the same physical model vehicles remain a dependence limitation; missing capture/session identifiers are not invented.
- [UCI Auto MPG, ID9](https://archive.ics.uci.edu/dataset/9/auto+mpg): R. Quinlan (1993), [DOI](https://doi.org/10.24432/C5859H). Use the supplied 398-row file with known outcomes, not the separate original 406-row file. Preserve horsepower missing values for training-only imputation. Retain exact `car_name` text despite its UCI ID annotation; no source row ID is a predictor.
- [UCI Servo, ID87](https://archive.ics.uci.edu/dataset/87/servo): Karl Ulrich (1986), [DOI](https://doi.org/10.24432/C5Q30F). This is a public historical servo-system simulation. The continuous source column `class` is renamed `rise_time` without changing its values; it is a regression target. The small sample does not establish performance in physical deployment.

All four UCI source pages state CC BY 4.0. Preserve attribution, including the Turing Institute acknowledgement for Vehicle. Raw and prepared tables remain local and ignored; only code, source links and aggregate metadata/hashes are tracked.

## Auto MPG chronology and grouping

The boundary rule was specified without outcomes: choose a whole observed year boundary whose future row fraction is closest to 25%, breaking ties toward the earlier boundary. Then purge only earlier rows whose exact car-name group appears in the future block. No seed or boundary is retried using labels or metrics.

This produces cutoff 80: 89 future rows (22.36% of the original 398 rows). Nineteen earlier rows across 14 name groups are purged, leaving 290 training rows. The outer share is 23.48% of the 379 retained rows. Training and outer have 222 and 83 exact name groups, with zero group overlap and strict time ordering. The target-free purge resolves the conflict between chronology and repeated names without moving old observations into the future period.

Exact name grouping does not unify spelling variants, manufacturers or broader model families. The target tests later model years and unseen exact names, not universal unseen automobile families. The temporal column remains the supplied two-digit year. For inner validation, use strictly earlier years and purge groups crossing the chosen validation boundary. Do not fall back to a random row split while claiming temporal validation.

## Proposed execution comparison — not yet frozen

- Cases: all four above, retained regardless of later quality or failure. No replacements selected from scores.
- Engine seed for a first pilot: 20261028. A second seed 20261029 is optional and must be included or excluded **before** the execution plan and outer barrier are frozen. Neither seed changes the outer partition.
- Proposed common per-run ceiling: 600 seconds total, 24 primary model trials and four CPU threads. Wall time includes planning, tools, search, diagnostics and finalization. Earlier natural completion is valid; 600 seconds is a ceiling, not a claim of ten minutes of training.
- Agent research cap remains at most eight secondary fits. Explicit two-, three- or four-fold paired CV requires up to four, six or eight fits respectively. Record completed folds and cache hits separately; do not describe partial diagnostics as the full requested CV.
- Exact arms, source/package SHA, API/model/response limits, process/RAM limits, run order and the decision to include a second seed are pending root confirmation. A true non-LLM control must use `FRANKEN_LLM=0`; disabling a toolkit is not equivalent.
- A standalone FLAML or LightAutoML reference, if included, must share the exact supplied training/primary-validation indices and preprocessing visibility with the corresponding comparison. Its internal trial count is not directly equivalent to 24 agent trials. Bound its wall time and CPU, report its internal portfolio/folds, and do not call it a matched agent ablation.
- Before execution, serialize trusted **training-side** primary/confirmation split indices in a separate file. Do not hand an AutoML runner the evaluator NPZ: it contains closed outer outcomes. Unsupported group/time semantics must fail explicitly or remain clearly declared; no convenience random split can replace the requested validation design.
- Freeze every attempt before any outer evaluation. Keep failures, timeouts, incomplete review/refit and rejected proposals in the denominator. Evaluate the entire preregistered set once at the common barrier; do not use its results to revise the same cases, seeds, inputs or thresholds.

Report task-level metrics and paired changes in their original units. Averages across RMSE and Macro-F1 are not meaningful without a preregistered normalization. Two seeds and four small cases cannot establish statistical dominance or Kaggle Grandmaster performance. Do not claim 30+ platform points from these measurements. Separate whether a new tool executes, whether the LLM uses its feedback, and whether outer quality improves.

## Constructor preflight findings

The exact experimental flat archive was initialized in both LLM modes for both seeds, without fits, provider calls or evaluator reads. All sixteen constructors had equal initial recipes/splits across modes and passed their individual technical checks. The reused V20 checker initially reported a failed aggregate because its total was hardcoded to seven datasets; the worktree checker now derives the expected count from the supplied manifest. The original V20 checkout/checker is unchanged.

Three small cases (`glass`, `auto_mpg`, `servo`) cannot provide the existing minimum independent confirmation reserve. The engine retains its automatic anchor when it cannot independently confirm a supervised LLM recipe. This is a real limitation of these cases for measuring a published LLM gain, not a failed model fit. They remain useful for execution, CV diagnostics and deterministic-backend comparisons, but must not be presented as four fully eligible tests of LLM promotion. `vehicle` has an eligible reserve. No threshold was relaxed, case discarded or split retried to improve this outcome. A subsequent broader LLM comparison needs additional eligible cases selected before quality evaluation, or a separately justified general small-data selection policy; neither is silently assumed here.

Follow-up preparation added four larger cases before any quality evaluation, preserving all original cases and thresholds: Banknote Authentication, Waveform v1, Electrical Grid Stability regression, Naval Compressor regression. See [source selection](../experiments/v21_confirmation_holdout/SOURCE_SELECTION.md) and its independent manifest. All sixteen constructor checks on the final experimental archive pass with eligible confirmation reserves and zero warnings. These datasets improve coverage of the current promotion mechanism; three are source simulations and do not establish broad real-world superiority. Their addition does not freeze an execution schedule or imply that any models have been evaluated.

## Reproduction and isolation

Preparation script: `scripts/prepare_v21_holdout.py`. Prepared manifest: `experiments/v21_holdout/data_manifest.json`, SHA-256 `6fdbd68e359b853217267a194218b79eb963f837bed5521b820208bf4fa9b94a`.

The manifest contains source archive hashes, complete member metadata, task/data hashes, source-row index hashes, training-only class counts and split limitations. It marks `execution_protocol_frozen=false`, `models_run_during_preparation=false` and `evaluator_arrays_reopened=false`.

Prepared inputs live under this worktree's `.local_setup/v21_holdout/cases/<case>`. Only `task.md` and `data/` belong in an agent task copy. Raw archives, `metadata.json`, the manifest and `.local_setup/v21_holdout/evaluator/*.npz` stay outside. Evaluator arrays were written once and never reopened; outer class counts and metrics were not inspected. The preparation script refuses to overwrite an existing attempt.
