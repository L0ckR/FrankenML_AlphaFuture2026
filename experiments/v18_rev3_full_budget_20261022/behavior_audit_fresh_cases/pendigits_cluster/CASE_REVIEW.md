# Pendigits clustering: saved inner-evidence review

Both runs completed naturally under the same frozen v18 rev3 archive, input and split. This review opened only task metadata and saved JSON/JSONL. It did not read train/test tables, prediction arrays/CSV, evaluator labels or outer comparison.

| Quantity | Offline | Adaptive MiniMax |
|---|---:|---:|
| Wall seconds, ceiling 10620 | 15.918 | 861.815 |
| Primary successful/attempted, ceiling 72 | 8/8 | 25/25 |
| Secondary physical fits | 0 | 0 |
| Complete full-data refits | 1/1 | 1/1 |
| Selected **inner silhouette** | 0.2639621496 | 0.2757370174 |
| API responses/attempts | 0/0 | 11/11 |

The task is correctly routed as clustering with target=None and public k=10. The declared external metric is adjusted_rand; internal selection is silhouette in one fixed raw-feature geometry standardized on the inner training portion. All primary model metadata records training_labels_used=False, test_features_used_for_fit=False, 5995 model/preprocessing training rows, 1499 silhouette validation rows and 10 clusters. The shared split archive hash is `f79df5f671dcc038545de877a72beb46bec454316c1d21e037131194e4fc88d3`. Both selected models are refit on 7494 rows. Saved output provenance reports the prescribed row_id/cluster schema; this audit did not independently reopen the CSV.

Offline exhausts eight configurations: KMeans/GMM, standard/robust scaling and log1p off/on. Its final scan finds nine already-seen variants and zero cost skips. Adaptive also ends with explicit search_exhausted: 25 records, 60 already-seen variants in the final scan, zero cost skips. Eight expanded children use parents outside the leading five. Neither run used its full time ceiling; more seconds alone do not add unseen recipes.

The LLM proposed a trajectory-shape hypothesis and generated code that appends 16 row-centered, uniformly normalized coordinates while preserving the original 16. A static row-wise-reduction rejection prompted one successful LLM repair before fitting. The resulting standard-scaled t003 slightly worsened its parent (.263962→.262851). A built-in robust-scaling descendant t005 improved to .275737 and is the final single selected model; the same code is actually applied in its 32-feature full refit. A separate local-stroke feature program (40 features), full-covariance GMM, more KMeans restarts and tighter tolerance did not improve their measured parents. All five direct LLM trials had nonpositive parent deltas. The selected code and LLM ancestry weights are both 1.0, but this does not establish causal or outer benefit.

Two inspect_trial actions retrieved existing trials without training. Both results were delivered to ordinary feedback and the final review; no supervised validate_recipe_pair or secondary fits were used. The LLM distinguishes the fixed-geometry silhouette proxy from evaluator-only ARI in its hypotheses and final discussion. Its tolerance follow-up returns exactly the parent's score and is described as a null result, not another gain.

All 11 API calls succeeded (including one repair and final review),charging 63182 observed output tokens against the 64000 soft allowance. API wall time is 777.6002 s. The final review is accepted with 38/38 independently checked scalar citations and valid delivered-ID/required-fact coverage. Latest LLM and primary records and both inspection results are visible. The final ledger retains two of 16 adverse primary comparisons and explicitly marks 14 omitted; the review acknowledges that limitation. Accepted citations prove delivered scalar consistency, not general reasoning quality. No model execution failure occurred, so the failure-memory path is not tested here.

Both modes use 8 threads, 26000 MiB and the declared pinned CPU sets. There are no semantic duplicate primary recipes, failed fits or incomplete refits. No outer ARI, semantic digit recovery, independent superiority or hackathon score is established by this inner audit.

Exact source/receipt/evidence hashes and per-trial deltas are in `case_findings.json` and schema2 `behavior_audit.json`.
