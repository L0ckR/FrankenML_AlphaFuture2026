# Original regression: completed inner-evidence audit

Both harness receipts are complete for frozen archive `f4ea8858db0d60a94fe17d69005a64328882e32e59aaac82223dca319822d2a7`. The saved auditor was run separately on this pair after completion; both outputs report zero evidence-read errors. This audit opened no evaluator arrays, prediction arrays, external scores or outer comparison. It launched no fits, API calls or tests and changed no frozen source.

| Mode | Primary trials | Secondary fits | Full refits | Outside-top5 branches / positive parent gains | Selected LLM ancestry weight |
| --- | ---: | ---: | ---: | ---: | ---: |
| offline | 72 | 0 | 3 | 33 / 9 | 0.00 |
| adaptive | 72 | 4 | 3 | 29 / 11 | 0.64 |

Both runs completed all 72 primary trials successfully and stopped at the configured primary-trial ceiling, with substantial wall budget remaining. Adaptive comprises 69 built-in and three LLM-origin primary trials; its code trial is already included in those 72. The four extra `trial_complete` events are the diagnostic pair on two folds. Full refits have separate records: the event totals are 72 offline and 76 adaptive, not an exceeded primary-trial budget. Recorded run elapsed times were approximately 502 and 1,129 seconds respectively, against 10,620 seconds allowed. No primary semantic duplicates were found.

The broader search was exercised: offline attempted 33 branches whose parent ranked below the top five, and adaptive attempted 29; nine and eleven respectively improved their parent on the same adaptive inner split. Such branches contributed selected descendants in both modes. This establishes that broader search ran, not that its external quality contribution is known.

The actual LLM sequence is recoverable from request-context hashes, structured citations, effective parent diffs and completed workers:

| Step | Actual change and evidence | Measured primary RMSE |
| --- | --- | ---: |
| `t016_39c48ae0`, calls 1–2 | LLM-authored code added floor area × January–April heating-degree proxy. It cited parent `t009_74976f70:score = 30.95235796401942`; the visible cold-weather slice had elevated loss. Code was applied and training completed; only the generated-code hash changed. | 31.013030526068164, worse than parent 30.95235796401942 |
| `t017_832d4b7b`, call 3 | LLM explicitly acknowledged the failed code child and cited its parent-comparison utility delta `-0.06067256204874383`. It selected the **built-in** temporal-history lag tool, `lag_columns=auto`, `lag_max_columns=1`; this was not newly generated feature code. | 30.928836221127565, versus parent 30.95235796401942 |
| `research_000`, call 4 → call 5 | LLM requested a real paired check of built-in child `t018_9f9cc00e` against LLM parent `t017_832d4b7b`. Four worker fits completed in 6.071 seconds. Secondary utility gains were `-0.14557185809255202` and `-0.21034783460885365`; mean `-0.17795984635070283`. | Primary t018 was 30.747786929299508, but both secondary comparisons worsened |
| `t019_965fe8f8`, call 5 | After reading `research_000`, LLM described the joint leaves/min-child change as split-sensitive and isolated `min_child_samples: 25 → 20`, retaining 31 leaves. It cited the two primary scores and all three secondary summary facts. Its hypothesis explicitly required beating t018 before displacing it. | 30.758008436430252, better than parent t017 but worse than t018 |

The research result was supplied in ordinary planning call 5 **before any subsequent primary fit**, and again in final-review call 6. Its saved wall reservation was 180 seconds for feedback, 10 for a follow-up fit and 480 for review/refit. This is observed execution of the new feedback path; the timing rejection boundary was not stressed here. The causal weather explanation remains a hypothesis: concentrated loss in a June-temperature slice does not prove that the proposed January–April formula explains it.

All six request payload hashes matched saved content. All 11 observed measured recipes were exact, and all 11 delivered regression-diagnostic subsets matched their saved source diagnostics, including residual deciles and feature-error slices. Payload sizes were 3,566–17,943 characters under the 18,000-character cap. Per-class context is inapplicable to regression; explicit oversized-recipe omission was not needed in this run.

The final ensemble has 64% structural LLM ancestry through `t009 → t017 → t018 → t020 → t024_df34b6c5`; the other members are `t066_d675600c` (20%) and `t067_84196944` (16%). The authored-code trial t016 and isolated follow-up t019 have no selected descendant weight. The 64% is lineage, not a causal attribution of quality. The selected lineage still passes through t018, whose secondary comparison was negative: diagnostic tools inform the LLM but do not automatically veto the primary-selection rule.

Final-review **reservation worked, acceptance failed**. There were six schema-valid API responses, no retries, and 60,910 charged output tokens out of 64,000. After call 5, the remaining 16,014 tokens could no longer admit an ordinary call at twice the largest observed charge (15,205), while the held review remained admissible. Call 6 ran after all 72 primary trials, returned in 165.566 seconds and produced a saved `rejected_evidence` receipt. It did not change selection.

The rejection has two distinct causes. First, one of 16 claims mistyped `t070_9875530b` as `t070_9878530b` (5 → 8); its numerical delta was correct, but the exact fact ID was unknown. Fifteen claims passed. Second, `visible_trials` accepts only full evidence IDs t024/t019, while the response also listed IDs that were actually delivered in `parent_comparisons` and the research action. Thus valid comparison references t068/t069/t071 and action references t017/t018 fail the reviewed-ID scope rule. Both required IDs, t019 and research_000, were listed and independently cited correctly; the recorded required-coverage flag is nevertheless false because it is coupled to the validity of all other IDs. This does not turn the review into a pass: the ID typo independently remains a real error.

The generic auditor's `latest_primary_trial_visible=false` means the last trial's **full evidence record** was omitted under context pressure. Its t071 parent comparison and exact scalar delta were delivered and discussed. A future audit should distinguish full-record visibility from comparison visibility. The review correctly treated secondary evidence as negative for t018 versus t017, not as confirmation of t024/t019, and did not claim an outer improvement. Free-form reasoning has not been automatically verified.

Each mode completed three full refits. In each, the publication guard rejected two partial-member outputs that worsened the unchanged inner prediction score; the complete selection was then published with full-refit completion confirmed. These are live guard triggers, not merely unexercised tests. They do not measure hidden-test quality.

A general, post-series contract correction is specified in [review_scope_followup_proposal.md](review_scope_followup_proposal.md). The frozen run and its rejected review remain unchanged. No claim of leaderboard points, Kaggle-level performance or unseen-data gain follows from this audit.

Machine evidence: [offline audit](behavior_audit_original_regression/offline/behavior_audit.json), [adaptive audit](behavior_audit_original_regression/adaptive/behavior_audit.json), and [pair summary with full trace and hashes](behavior_audit_original_regression/pair_summary.json). Auditor SHA-256: `6ed009ae4581bbc51851012f31831210154c1d3832ffc89225855a3d580f57f2`.

| Evidence | SHA-256 |
| --- | --- |
| offline / harness_receipt.json | `7990d0b3455959bd1ec81646cd89292f78d8cc47edd1e16ff9f9189f45025e37` |
| offline / trials.json | `f827d1304dadbe533233adbccf8edb202207cbc930bc053b957b128f48511992` |
| offline / llm_events.jsonl | `32f17d15b504252f81aa846bfc42ebe4e0275a0cad0e8fd1a75f34a5fe35f09f` |
| adaptive / harness_receipt.json | `789950d8543d2710faa1b39b48ff942f1c5d0e1c8730cba9d4a470907b4ae8f9` |
| adaptive / trials.json | `f07d052b44ffd6a3a983633cf31e4c3ac1f82d583b80ce91e2a5ad6f2bac0a93` |
| adaptive / llm_events.jsonl | `865481711da2e30c3e344cfcd89c974f8d50c228009d5de3a64587ff5ec03f37` |
| adaptive / llm_final_review.json | `154c6cb9ca384cb9bb45732e1c140b1a5d5f7e39dd695f5967581d9b285fe634` |
