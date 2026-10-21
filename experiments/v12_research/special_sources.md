# v12 special-task design evidence

Research date: 2026-10-21. These are primary research and official executable
examples/documentation, not a claim that the implementation reaches current
SOTA. No external benchmark labels were used to choose these recipes. The
public-notebook and competition-report review below was completed separately
after source freeze; its deferred ideas do not change this evaluated archive.

## Clustering

- [Official KMeans/MiniBatchKMeans example](https://scikit-learn.org/stable/auto_examples/cluster/plot_mini_batch_kmeans.html)
  demonstrates the computation/solution tradeoff of minibatches. Implement both
  as separate candidates, not as allegedly equivalent estimates.
- [GaussianMixture API](https://scikit-learn.org/stable/modules/generated/sklearn.mixture.GaussianMixture.html)
  supports diagonal, spherical, tied and full covariance plus regularization.
  Diagonal covariance is the bounded default; full/tied covariance is limited
  to 128 coordinates. Multiple initializations use training fit quality only.
- [Preprocessing guide](https://scikit-learn.org/1.5/modules/preprocessing.html)
  documents standardization and robust scale alternatives. Our optional log1p
  is a candidate transform for training-nonnegative numeric columns; it is not
  selected using hidden labels.

The task's evaluation transform is independent of the candidate: original
features, train-fitted medians/scales and categorical one-hot coordinates.
Engine must call `clustering_geometry` on original frames once and reuse the
same geometry and indices for all candidate silhouettes. At most 2000 heldout
rows, chosen with a fixed seed independent of labels/predictions, bound pairwise
cost. Declared cluster count is fixed; otherwise parent search may choose K on
inner silhouette. Cluster IDs are nominal and must never be averaged.

## Unsupervised anomaly scores

- [ECOD paper, Li et al., TKDE 2022](https://arxiv.org/abs/2201.00382)
  motivates marginal empirical tail probabilities and aggregate anomaly scores.
  It provides a useful inexpensive detector with a different bias from trees;
  this does not establish universal superiority or optimal ensemble weights.
- [Authors' PyOD ECOD implementation](https://pyod.readthedocs.io/en/latest/_modules/pyod/models/ecod.html)
  combines left, right and skew-directed tail surprises. It concatenates query
  observations with stored training observations during inference. Our small
  independent implementation is explicitly **ECOD-style inductive scoring**:
  training CDFs and skew directions stay fixed. This avoids inference-batch
  dependence and does not claim exact reproduction of PyOD scores.
- [Official novelty/outlier guide](https://scikit-learn.org/1.5/modules/outlier_detection.html)
  distinguishes contaminated unsupervised training from clean novelty training.
  IsolationForest uses `contamination='auto'`; its threshold is irrelevant to
  continuous anomaly ranking.
- [Official LOF novelty example](https://scikit-learn.org/stable/auto_examples/neighbors/plot_lof_novelty_detection.html)
  warns against using novelty prediction on fitting observations. Training
  reference scores use `negative_outlier_factor_`; new rows use negative
  `score_samples`. LOF is optional because distance concentration, computation
  and contaminated dense clusters can make it unsuitable.

Default recipe is equal train-reference percentile weighting of IsolationForest
and the ECOD-style detector. Optional LOF adds a third equally weighted term.
This is a predeclared label-free recipe, **not ROC-AUC model selection**.
The module rejects any unsupervised y_train/y_valid. All stored calibration
scores are fitted-training scores; no test observations fit the CDF/transform.
Percentiles are anomaly ranks, not calibrated class probabilities. Reference
percentiles can tie/saturate on extreme novel observations; no performance
guarantee is implied. Parent must not call hidden AUC an internal objective.

## Grouped learning to rank

- [LightGBM 4.6.0 LGBMRanker API](https://lightgbm.readthedocs.io/en/v4.6.0/pythonapi/lightgbm.LGBMRanker.html)
  supplies query-length groups for training and evaluation. We sort query
  members internally for fitting, preserve input order for predictions, and
  reject overlapping validation queries.
- [LightGBM ranking parameters](https://lightgbm.readthedocs.io/en/latest/Parameters.html#label_gain)
  define exponential label gain. The module explicitly supplies grades 0..30
  mapped to `2**grade - 1`; relevance must be finite nonnegative integers.
- [CatBoost ranking objectives](https://catboost.ai/docs/en/concepts/loss-functions-ranking)
  supports CPU YetiRank NDCG mode since version 1.2.1. Both objective and metric
  explicitly use exponential gain and logarithmic position discount.
- [CatBoost NDCG definition](https://catboost.ai/docs/en/references/ndcg)
  describes native tie handling. Early stopping uses native library metrics;
  final parent model selection must use the task's exact NDCG implementation,
  including tie averaging, query averaging and zero-ideal convention. Native
  early stopping is not claimed identical on tied scores.

Both rankers use train-only FeatureBuilder transformations and CPU budgets.
Group IDs are removed before feature fitting and never transformed as input.
CatBoost ranking feature importance is omitted to avoid an additional expensive
LossFunctionChange computation. Effective tree counts survive final refit.

## Resource and scope limits

Only existing allowed packages are imported. Models are pickleable; no network,
model downloads, external labels or data-specific column names are used.
Dense distance expansion is capped at 2048 coordinates and 100 million values;
unsupervised model fitting at 100000 rows, LOF at 10000, all feature-only seed
subsamples. Prediction transforms are chunked. Expensive native fits remain
subject to the parent worker's hard process timeout/memory cap; callbacks and
KMeans/IsolationForest checkpoints provide cooperative stops where available.
No unbounded user-provided thread, device, objective or file parameters reach
estimators. The initial local tests are synthetic contract tests, not evidence
of quality on new real tasks. An offline run has no LLM-generated hypotheses.

## Public notebooks and competitive methods actually reviewed

Access evidence is recorded in `special_sources_notebook_code_review.json`:
five raw notebook JSON files were downloaded, parsed and their code cells read.
None was executed; embedded output scores are not independently reproduced.
Four notebooks have pinned repository commits; the CatBoost notebook was
retrieved from master and identified by an exact content SHA because its commit
API request timed out. GitHub's rendered notebook page exposed only metadata;
raw.githubusercontent.com supplied the actual code. No Kaggle notebook access
or execution is claimed.

### Clustering notebooks and broader comparison

1. [HDBSCAN authors: Comparing Clustering Algorithms](https://github.com/scikit-learn-contrib/hdbscan/blob/bb01526bf18c92e35ca0b4f5307c6d4248ddf5dc/notebooks/Comparing%20Clustering%20Algorithms.ipynb).
   Read 13 code cells (34 total), especially cells 9, 12, 21, 24, 27 and 31.
   The notebook compares timed fit-predict assignments for centroid, spectral,
   agglomerative and density methods on the same nonconvex example. This is
   exploratory illustration, not a heldout leaderboard. Implemented: a portfolio
   acknowledging different cluster geometry, rather than treating KMeans as
   universally best. Deferred: graph/spectral and density families, whose
   train-to-new-row assignment and noise-label semantics need a separate
   contract. Spectral/graph construction can also exceed bounded CPU/memory on
   large tables; no speed claim is transferred from the two-dimensional demo.

2. [HDBSCAN authors: Flat clustering](https://github.com/scikit-learn-contrib/hdbscan/blob/bb01526bf18c92e35ca0b4f5307c6d4248ddf5dc/notebooks/Flat%20clustering.ipynb).
   Read 24 code cells (46 total), including 3, 13, 24, 26, 29 and 42.
   It demonstrates extracting different K from one hierarchy, approximate
   prediction on new rows, and membership thresholds that return noise (-1).
   This establishes that an inductive HDBSCAN extension is feasible; claiming
   that HDBSCAN cannot predict new rows would be incorrect. Deferred because
   the separate hdbscan package is outside the pinned dependency set and its
   noise output needs an explicit policy for mandatory 0..K-1 submissions.
   Its illustrative scaler is fitted before the split; our evaluation must
   retain train-only fitting instead. No illustration labels enter our agent.

3. [Gagolewski: A framework for benchmarking clustering algorithms](https://arxiv.org/abs/2209.09493).
   Read the primary abstract/benchmark motivation, not the complete study.
   It motivates diverse datasets and multiple valid reference partitions.
   Implication: one Seeds silhouette cannot establish clustering SOTA; the
   geometric objective and auxiliary biological ARI must remain distinct.

### Anomaly notebooks and SOTA scope

1. [PyOD authors: Model Combination](https://github.com/yzhao062/pyod/blob/f0d0967d162ed46150cfa39ca61ffd1e7f78404b/notebooks/Model%20Combination.ipynb).
   Read all 7 code cells (8 total). Cells 4–6 fit 20 kNN detector scales,
   normalize detector scores using training scores and compare average, maximum,
   average-of-maxima and maximum-of-averages. Implemented principle: put detector
   outputs on a common training-reference scale before a fixed average. Our
   percentile calibration is an adaptation, not the notebook's standardization.
   Deferred: 20 neighbor fits and AOM/MOA searches, which add resource cost and
   cannot be selected honestly by hidden AUC. The notebook's labeled evaluation
   calls are for reporting and must not become our label-free selection rule.

2. [PyOD authors: Compare All Models](https://github.com/yzhao062/pyod/blob/f0d0967d162ed46150cfa39ca61ffd1e7f78404b/notebooks/Compare%20All%20Models.ipynb).
   Read all 7 code cells (8 total), particularly detector construction in cell 4
   and fitting/scoring in cell 6. It includes IF, LOF35, histogram, robust
   covariance, kernel, PCA and locally selective ensembles. The toy data has
   known contamination and visual in-sample comparisons; these scores do not
   justify choosing a hidden-test detector. Implemented: complementary IF/tails
   with optional LOF; continuous scores without known contamination. Deferred:
   OCSVM/kernel and locally selective pools due scaling costs and missing valid
   label-free selection evidence. These are candidates for a future frozen
   study, not assumed improvements.

3. [ADGym, NeurIPS 2023 paper](https://proceedings.neurips.cc/paper_files/paper/2023/file/de670b9d118229d09d9a9bd9dec2598b-Paper-Datasets_and_Benchmarks.pdf)
   and [official authors' repository](https://github.com/Minqi824/ADGym).
   Read the introduction/design table and repository's executable quick-start
   and dependency list; the complete experiment code was not reviewed.
   Its leading-method comparisons concern weak supervision and design search,
   including labeled anomalies and pretrained meta-selection infrastructure.
   Deferred: neural/meta-selected methods require additional training libraries,
   many trials and a supervision/resource contract absent here. Importing its
   reported SOTA into a wholly unlabeled IF/ECOD task would be misleading.

### Ranking notebook, winning report and modern objective comparison

1. [CatBoost authors: Ranking tutorial](https://github.com/catboost/catboost/blob/master/catboost/tutorials/ranking/ranking_tutorial.ipynb).
   Read all 30 code cells (59 total); SHA256
   `202c295c66ec00b5dd8bf6f7e92a081cc35957278d5e9393b2e04f6bccf55a4e`.
   Cells 19/27 construct query-aware Pools and fit with an evaluation Pool;
   cells 36–48 compare ranking losses; cells 41/42 explicitly build document
   pairs. Implemented: query groups outside features, validation queries,
   rank-specific boosting and early stopping. We deliberately do not copy the
   tutorial's relevance rescaling in cell 15: changing ordinal grades changes
   exponential NDCG gain. Its file named test is used as an eval_set, so it must
   be replaced by internal validation in our hidden-test protocol. Deferred:
   explicitly enumerated pairs, GPU execution and broad loss sweeps, which add
   quadratic-query cost or violate this CPU-only budget.

2. [Gulin et al.: Yahoo transfer-track winning YetiRank report, 2011](https://proceedings.mlr.press/v14/gulin11a/gulin11a.pdf).
   Read abstract and sections 4.2–6, including runtime and tie discussion.
   It provides competition evidence for pairwise boosting and uncertainty-aware
   judgments, not a transferable score target. The reported solution used 6000
   trees and about eight hours on four cores. Implemented family: bounded
   YetiRank alongside LambdaRank. Deferred: inferred label-confusion matrices
   and competition-sized boosting, which require suitable repeated judgments
   and exceed the present execution budget. Near-identical documents with
   conflicting labels also motivate retaining an explicit tie convention.

3. [Lyzhin et al.: Which Tricks Are Important for Learning to Rank?, revised 2023](https://arxiv.org/html/2204.01500v2).
   Read sections 2.3–4.3 and parameter-search setup. The study reports strong
   GBDT ranking results and analyzes stochastic smoothing and objective
   alignment. Implemented: LambdaRank plus metric-specific YetiRank mode with
   explicit exponential gain/log discount. Deferred: YetiRankPairwise (the
   authors report substantially higher runtime without consistent preliminary
   benefit), StochasticRank and 100-trial optimization per method. The paper
   actually finds classic YetiRank stronger than metric-specific YetiLoss for
   NDCG in several settings; therefore our NDCG-mode choice is a bounded design
   decision, **not proof that the chosen objective is universally optimal**.

These sources establish concrete options and caveats. They do not establish a
2026 universal SOTA method or demonstrate that v12 matches a published winner.
Frozen new-data comparisons remain the evidence for this archive's behavior.
