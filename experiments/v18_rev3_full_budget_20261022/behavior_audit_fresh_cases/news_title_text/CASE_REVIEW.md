# News title text — completed inner behavior audit

Both frozen rev3 arms finished naturally with exit 0. The adaptive run used text-aware error analysis and rejected a class-weight hypothesis after two negative secondary folds, but no direct LLM child improved its parent and no LLM lineage reached the final ensemble. These are development observations, not outer scores or evidence of Kaggle/SOTA quality.

| Recorded outcome | Offline | Adaptive |
|---|---:|---:|
| Successful primary / attempted | 72 / 72 | 72 / 72 |
| Secondary model fits | 0 | 8 |
| Completed full refits | 3 / 3 | 3 / 3 |
| Wall seconds | 284.285 | 1257.253 |
| Selected inner macro-F1 | 0.717773762761 | 0.717592672822 |
| Selected LLM ancestry weight | 0 | 0 |
| Rejected partial refit publications | 2 | 2 |

Both stopped at the 72-trial ceiling, with about 10,328 and 9,355 seconds respectively still recorded. No primary execution failures or duplicate semantic fingerprints occurred. Thus failure-context delivery was not exercised here. The adaptive inner difference from offline is −0.000181089938; model search and selection both reuse the same inner labels, so this is not a generalization estimate.

The input contract retained original class codes **b/e/m/t**, raw `TITLE`, and `PUBLISHER`/`HOSTNAME` categories. `story_group` and `row_id` are excluded from the three model inputs. Logged primary validation uses 258 training and 62 validation groups, 14,456/3,478 rows, group/component/duplicate overlap zero and all four classes on both sides. The first twelve builtin trials match exactly across arms in effective recipe, score, semantic fingerprint and split hash. These checks use saved split metadata; group membership was not recomputed from arrays. The source subset is 400 story/title components, not the full published corpus; publisher identities can recur across the split.

Text support was actually fitted. Primary `text_linear` metadata records word TF-IDF ngrams 1–2, and the selected variants also use character-within-word ngrams 3–5. Their primary vocabularies contain 22,645 word features and 30,000 character features, fitted on 14,456 training rows; publisher/hostname categories are encoded separately. Full refits rebuild the vocabulary on all 17,934 supplied training rows, yielding 27,358 word plus 30,000 character features, with zero validation rows. None of the selected text models uses generated code. `alpha` appears in some builtin requested recipes but classification's effective parameter is `C`; requested parameter lists are not taken as proof of distinct execution.

The actual adaptive sequence was:

| Trial/action | Actual change and observation |
|---|---|
| `t012_ce005afb` vs `t001_f799a79d` | Generated row-local log whitespace-word count, with the text recipe otherwise unchanged. Macro-F1 0.698568739371 → 0.695045925558 (−0.003522813814). The extra numeric column is present in text encoding metadata. |
| Builtin `t013_6a5cc54b` | Same generated code, `C` 4 → 0.5; score 0.702379940508. This is a builtin follow-up on an LLM-derived branch. |
| `research_000`, requested at call 4 | Paired comparison of `t013` against `t012`, isolating `C` with the same code. Gains +0.000267643108 and +0.012961020240, mean +0.006614331674. This does not isolate the generated feature's effect. |
| LLM `t015_3080338f` | `C` 0.5 → 0.25 after class-b recall / excess class-t predictions were inspected. Score 0.694158840865 (−0.008221099643). |
| LLM `t016_a0c7f8fd` | Class-weight power 0 → 0.5; score 0.702097022670 (−0.000282917838). The effective recipe also materializes `max_class_weight=100`. |
| `research_001`, requested at call 7 | Same weighted candidate vs unweighted `t013` on locked secondary folds: gains −0.001490384097 and −0.012267764819, mean −0.006879074458. The stated freeform criterion was to abandon intermediate weights if both folds lost. |
| LLM `t018_db2abc0c`, call 9 | Explicitly cites the negative secondary evidence and retains weight power 0. Requests conditional domain weighting as the only effective recipe change. Score remains exactly 0.702379940508. |

The domain-weighting result has an important execution distinction: the estimator reports **requested=true, applied=false**, `reason=weak_domain_signal`, domain OOF AUC 0.537251268399. Consequently the equal score is not evidence about the usefulness of applied weights. Final context contains the requested/effective domain setting but drops the applied/reason metadata. The review calls this a valid negative comparison without the activation caveat. This is a generic instrumentation/compaction limitation found in the frozen run; nothing was changed or rerun to repair its result.

There were ten provider requests: eight successful responses and two `TimeoutError`s at planner calls 3 and 8. Call 8 received `research_001` but timed out; successful ordinary feedback is demonstrated by call 9's citations, stated rejection of class weighting, and executed `t018`, not by delivery alone. The final review at call 10 used a 17,697-character payload, had 23 checked scalar claims, and independently passed visible-ID, claim-value and required-recent-evidence coverage. It retained the negative `research_001`; the older positive `research_000` was omitted. The reviewer explicitly acknowledged that the failed weighted recipe itself was not visible rather than inventing its details. Accepted citations do not verify the prose's mechanism interpretation.

Final offline weights are text `t013` 0.5265, CatBoost `t070` 0.3735 and text `t012` 0.1. Adaptive weights are text `t028` 0.585, CatBoost `t070` 0.315 and text `t029` 0.1. All six selected members have entirely builtin ancestry. Both arms retained the original complete ensemble checkpoint while two inferior partial refit subsets were rejected, then published all three completed refits. Text refits satisfy their converged-fit contract; adaptive `t029` converged in 71 iterations against a recorded cap of 87, rather than stopping at a deadline. This does not measure full-refit prediction quality.

Evidence: `behavior_audit.json`/`.md` are schema2 outputs produced through `scripts/audit_v18_full_budget.py`; `case_details.json` records the extra text/activation/refit details and hashes; `initial_prefix.json` records the initial comparability snapshot. Archive SHA-256 is `9d84250104f060de0f0ee6aa362a43840dbfd1b06cdca885449ecfba8bfa8765`; split SHA-256 is `e9332876fac46d15be2dc6fa51ec7776cb32e9996fc4680c5c52393d8f5e97f8`. No CSV, NPZ, model, prediction values, evaluator labels or outer scores were opened. No model fits, API calls, retries, source edits or benchmark restarts were made by this audit.
