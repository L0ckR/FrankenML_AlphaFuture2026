# V20 preparation handoff

Seven sources were prepared in one successful attempt before any model or API run. The new manifest is `data_manifest.json`, SHA256 `96f776beae0957069c4766921d51fa06c266fef03f32f704a5eeb573c0f4345e`. The outer seed is20261026, with engine seeds20261026 and20261027 using the same outer rows. Execution remains unfrozen.

| Case | Training rows | Outer rows | Predictors | Declared task/metric |
|---|---:|---:|---:|---|
| iranian_churn | 2,530 | 620 | 13 | Classification / Macro F1 |
| parkinsons_motor | 4,601 | 1,274 | 19 | Regression / RMSE |
| farm_ads_text | 3,322 | 821 | 1 text column | Classification / Macro F1 |
| yeast_cluster | 1,184 | 300 | 8 | Clustering / silhouette |
| shill_bidding_anomaly | 5,070 | 1,251 | 9 | Anomaly detection / ROC AUC |
| sushi_preferences_rank | 9,660 | 2,340 | 17 | Ranking / NDCG@10 |
| power_plant | 7,648 | 1,920 | 4 | Regression / RMSE |

All outer partitions have zero exact-predictor overlap. Parkinson's outer split has33 training subjects and9 held-out subjects. Farm Ads preserves source text and original−1/1 labels; no global vocabulary is supplied. The power-plant parser reads exactly one worksheet of a workbook containing repeated reshufflings. SUSHI query rows are sorted by catalog item ID, independently of the source preference order; the first item in each original order receives relevance9 and the last receives0.

`tests/test_v20_preparation.py` passed11 synthetic checks. They cover pinned immutable helpers,40-case novelty exclusion, transitive/duplicate groups, no seed retry for class coverage, label/text separation, SUSHI order orientation and target-independent row order, reading only the first power-plant worksheet, formula rejection, and supervised versus label-free serialization. They fit no models and read no real evaluator array.

`current_loader_preflight.json` checks all seven prepared tasks at both engine seeds against the current development loader. `previous_loader_preflight.json` checks the four supervised controls against exact extracted V19 rev2, archive SHA256 `44f3d23c5b0d95e005f0d4728255eee9843b8dd26d1fba547dd0fc88be73eb38`. All task types, metrics, targets, class vocabularies, text detection, predictor counts and declared query/group exclusions passed. The four previous-release seed20261026 inner split hashes equal the current loader's hashes. These are loader/split checks, not model or quality validation; final V20 source changes require a fresh preflight before execution freeze.

Two structural limits are explicit. In Shill Bidding, auction and exact-predictor grouping yields804 components with at most26 rows, zero outer auction overlap, and516 bidders appearing on both sides. Grouping both auctions and bidders would connect all6,321 observations into one component. The selected task therefore tests held-out auctions, not unseen bidders; source labels are semi-automatically assigned proxy annotations. No such identifiers or class labels enter anomaly task inputs.

For SUSHI, the outer split keeps complete respondents and identical observed demographic profiles together. The current ranking inner splitter holds complete query IDs but allows516/535 distinct identical predictor rows across its two inner split seeds when different respondents share a profile and item. This limitation is present in the manifest and is not hidden by the technical preflight PASS. The final agent's generic split policy is still under development; the parent was informed before freeze. Source item descriptors include author-supplied survey aggregates treated as available catalog information. No new preference aggregate is constructed by preparation.

Raw ZIPs, task tables and evaluator arrays remain ignored under `.local_setup/v20_holdout/`. SUSHI forbids redistribution and is used locally for research. Preparation parses original labels only for training-target/evaluator serialization and declared vocabulary checks; no evaluator array has been reopened and no prediction metric has been calculated. No source changes, old runner edits, ZIP creation, commits or launches were performed by this preparation task.
