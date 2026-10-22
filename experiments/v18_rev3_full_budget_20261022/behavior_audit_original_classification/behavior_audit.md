# Rev3 original classification: completed inner-only audit

Both modes completed naturally under archive SHA-256 `9d84250104f060de0f0ee6aa362a43840dbfd1b06cdca885449ecfba8bfa8765`. Each reached the **72-primary-trial cap**, with no failed primary fit and no repeated semantic fingerprint. This is the already exposed original-task development split, not new unseen evidence. No outer labels, evaluator arrays, prediction arrays/CSVs, extra model fits or API calls were used by this auditor; source, runner, archive and inputs were not changed.

| Mode | Primary attempts / successful | Secondary research fits | Full refits | Engine elapsed seconds | Selected inner macro-F1 |
|---|---:|---:|---:|---:|---:|
| Offline | 72 / 72 | 0 | 2 / 2 | 3574.330 | 0.624932749 |
| Adaptive | 72 / 72 | 8 / 8 | 3 / 3 | 3700.013 | 0.628153129 |

The inner-score difference is +0.003220380. It is adaptive development evidence, not an outer-quality or causal LLM benefit. These are trial-limited runs: roughly 6,900–7,000 seconds of the configured wall ceiling remained. The eight secondary fits and refits are additional work, not part of the 72 primary trials.

## Comparable start and runtime behavior

The first seven recipes, scores, best iterations, fingerprints and split hashes matched exactly before LLM intervention. The primary split hash was `11b56584629f2365560e79b6f6083320223b87d264f56edb01fd18528b5c38f8`; see `initial_prefix_comparability.json` for snapshot hashes. The earlier dispatcher interruption happened before classification and did not repeat completed regressions; continuation sidecar hashes are recorded separately in `dispatcher_provenance.json`.

All 20 primary HistGB fits (14 offline, 6 adaptive) completed with effective max_features float1.0. Their requested recipes omitted that parameter, so **this does not directly exercise the old explicit max_features=1.0 normalization regression**. The explicit XGBoost subsample=1.0 candidate did execute successfully. No primary worker error occurred, so the new latest_execution_failure delivery/recovery path was **not exercised live**. Its absence must not be counted as a passing live recovery test.

The adaptive run made 12 API attempts: 11 successful responses and one planner timeout (call10, 180.1 seconds). Call11 recovered normally. Known successful completion usage was 47,245 tokens; timeout usage is unknown. The local budget charged 50,445 against64,000, including the conservative3,200-token unknown-usage charge. A reserved call reached final review as call12. All12 admission checks preserved the configured review reserve; this is a soft budget, not a provider-enforced output limit.

## Actual LLM experiments and feedback

Seven primary trials were directly proposed by the LLM; two improved over their measured parent and five worsened. All seven completed. The generated feature was exactly one row-wise expression, log((source bytes + destination bytes +1)/(source packets + destination packets +1)), cast to float before addition. It increased inputs42→43 and was retained by the exact code SHA `4c33641cc6fb2122ea11edd1aedd4d1f1f5aff33c3e9fd3cf43a941841d77c20`. Subsequent trials preserved the measured parent settings outside the stated effective changes.

| Direct LLM trial | Measured parent | Effective changed paths | Same-split macro-F1 delta |
|---|---|---|---:|
| t009_cf4eb9ed | t005_fea5f84d | feature_code_sha256 | +0.0003612 |
| t010_01c460ef | t009_cf4eb9ed | class_weight_power | -0.0144878 |
| t011_98d4db06 | t009_cf4eb9ed | class_weight_power | -0.0042722 |
| t012_9a7bc8f6 | t009_cf4eb9ed | params.subsample | -0.0015995 |
| t013_3a24de34 | t009_cf4eb9ed | features.category_interactions, features.interaction_max_cardinality, features.max_category_interactions | +0.0030520 |
| t014_d24a0d2a | t013_3a24de34 | features.max_pairwise_features, features.pairwise | -0.0037830 |
| t016_c62b2e1c | t015_8a532b04 | class_weight_power | -0.0079835 |

The first generated feature's tiny gain prompted call3 to request research_000, t009 versus t005. Its two secondary gains were −0.0023542/+0.0050132 (mean+0.0013295). Call4 received and cited this mixed result before testing higher class weight. After that change worsened macro-F1, call5 correctly identified that minority recall had risen while precision fell; weight0.6 also worsened. Call6 then changed row sampling instead of repeating the same recipe, but that too worsened.

Call7 introduced three categorical crosses, obtaining +0.0030520 on the primary split. Call8 requested research_001, t013 versus t009. The two gains were +0.0111349/−0.0024347 (mean+0.0043501). Call9 received and cited both mean and negative minimum before adding12 numeric ratios/differences, which worsened. These eight secondary fits excluded all14,822 primary validation rows and used59,687 primary training rows. The two correlated holdouts are additional development diagnostics, not independent external validation, statistical significance or an OOF feature contract.

There is a substantive decision-quality limitation: **call8 explicitly promised to reject the categorical-cross hypothesis if its minimum fold gain was nonpositive, but call9 retained the crosses despite the negative minimum**. The result was delivered and cited correctly; this was inconsistent adherence to the stated falsification criterion, not a context-delivery failure. Similarly, neither mixed research result establishes robust generalization. A separate explanatory overstatement in call7 said additive splits cannot represent the proposed interactions, although the depth6 XGBoost parent can already represent interactions; explicit crosses remain an empirical feature hypothesis.

## Exact context and final review

All12 saved payload hashes passed independent reconstruction. All26 visible recipe observations matched their exact normalized recipe representation, including generated-code references; all26 numeric weakest-class observations matched the recorded support/precision/recall/F1. The bounded views retained two weakest classes out of ten, not a complete class report. There were no malformed evidence reads.

Call12 sent a17,294-character final payload and produced an accepted review:20/20 scalar citations and all required IDs passed independent checks. The latest LLM trial t016 and latest tool result research_001 were present. The review correctly described mixed secondary evidence, absent outer scores and unresolved causal mechanisms, and did not modify selection.

Coverage is nevertheless narrower than complete error analysis. The latest LLM trial's absolute score/status were visible, but its parent score and **−0.007983479** parent delta were absent: parent_comparisons contained only t068–t071. The review explicitly noted that the relevant parent scores were unavailable and called t016 an observed execution success; it did not diagnose that last failed quality hypothesis. Thus an accepted ID/scalar-citation contract does not establish that the final review received or explained every needed negative comparison. A future generic improvement is to protect the latest LLM parent comparison alongside its recipe and diagnostics, independently of the recent-comparison window. No change was made during this frozen run.

## Final selection, ancestry and full refit

Offline published ExtraTrees t067 at0.65 plus HistGB t012 at0.35. Adaptive published XGBoost t018 at0.819, LightGBM t056 at0.100, and HistGB t008 at0.081. The XGBoost branch descends through t005→t009→t013→t015→t017→t018: generated feature, categorical crosses, then built-in weight/capacity/log-feature refinements. Its recursive LLM-ancestry weight is **81.9%**, with no unresolved ancestry. This is structural lineage, not proof that81.9% of the quality gain was caused by the LLM. Directly proposed worse children were not selected.

All five refits used74,509 training/target rows and zero validation rows. Requested/actual fixed iterations matched: offline400/400 and192/192; adaptive66/66,9/9 and160/160. All completion flags were true, no cooperative deadline was reached, and complete selected membership was published.

The refit publication guard was exercised live: one offline and two adaptive incomplete subsets were rejected because their unchanged-inner-prediction scores were below the incumbent blend. Offline rejected0.6117906 versus0.6249327; adaptive rejected0.6262354 and0.6257746 versus0.6281531. The original checkpoint remained until the full selected blend was available. Final inner score was unchanged by refit selection. Harness receipts record completed runs and prediction hashes; this audit read those metadata hashes without opening prediction files or measuring hidden-test quality.

## Artifacts and limits

`behavior_audit.json` contains per-call checks, API usage, all primary/secondary/refit counts, exact final weights, ancestry, refit completion/guard records, successful HistGB parameter types, review claims and evidence SHA-256 hashes. `dialogue_observations.json` preserves the earlier ordinary-dialogue snapshot; its source files were still growing then. Final evidence hashes are in `behavior_audit.json`.

This establishes a real hypothesis→measurement→feedback loop, complete refits and protected review delivery. It also exposes inconsistent falsification decisions and a missing final parent comparison. It does not establish Grandmaster/SOTA performance, an outer-score gain, or live recovery from a worker failure that did not occur.
