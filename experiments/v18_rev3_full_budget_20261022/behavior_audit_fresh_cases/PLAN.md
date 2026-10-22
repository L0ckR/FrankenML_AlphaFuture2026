# Fresh-case inner behavior audit

Scope: the unchanged v18 rev3 ZIP and the four frozen new cases. This audit reads task descriptions, manifest metadata, and saved JSON/JSONL/log artifacts only. It does not read CSV, NPZ, predictions, evaluator arrays or outer scores, launch models/API calls, or change a running experiment. A pair is reported only after both natural completion receipts. The parent performs the separate outer evaluation after all twelve runs.

For each pair, separate primary attempts, secondary validation fits and final refits; compare declared and recorded resource/split contracts; trace actual LLM interventions, feedback delivery, selected ancestry and final-review evidence. Use the schema-2 saved-run auditor. Accepted citations and selected ancestry are not causal attribution or proof of quality improvement. Receipt claims about CSV checks and label exclusion are recorded as harness evidence, not an independent file-access trace.

| Case | Contract and specific checks |
|---|---|
| superconductivity | Regression/RMSE in original target units; material_group excluded from predictors and group-disjoint inner validation. Check residual/tail hypotheses, exact parent recipes, actual fitted transformations and mixed secondary evidence. |
| online_shoppers | Classification/ROC_AUC with positive-class-1 probability output. Distinguish probability ranking from hard-label threshold tuning. Check class mapping and validation grouping. |
| news_title_text | Classification/macro-F1 with original b/e/m/t labels. TITLE is text; story_group is non-predictive. Verify fitted text/TF-IDF pathway and selected members, rather than merely proposed text flags; check word/character/vocabulary hypotheses and per-class feedback. |
| pendigits_cluster | Label-free clustering with public k=10; internal silhouette selection versus outer adjusted Rand. Check fitted preprocessing, cluster recipe, valid research actions and final review; no semantic accuracy/ARI claim from internal criteria. |

Public historical datasets may have appeared in pretraining. These fixed cases do not establish independence from pretraining or comparability with published random-split leaderboards.
