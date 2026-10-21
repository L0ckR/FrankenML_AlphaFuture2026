# Rev3 original regression: inner behavior audit

Both regression processes completed naturally with executor return code 0. This report covers only that pair, not completion of the twelve-run suite. No outer labels, prediction arrays, external comparison, model fits or API calls were used by this audit. Frozen source, recipes, inputs and old run artifacts were not changed.

| Mode | Successful primary trials | Secondary fits | Full refits | Branches outside top 5 / positive parent gains | Selected LLM ancestry |
| --- | --- | --- | --- | --- | --- |
| Offline | 72 / 72 | 0 | 3 / 3 | 33 / 9 | 0% |
| Adaptive | 72 / 72 | 8 | 3 / 3 | 21 / 8 | 84% |

Adaptive contains 68 built-in and four LLM-origin primary trials. Its 80 `trial_complete` events comprise 72 primary plus eight secondary fits; the four LLM trials are already counted within 72. Full refits have separate records. Both searches reached the primary-trial ceiling with substantial time remaining: approximately 566 and 1,266 seconds, respectively, against 10,620 allowed. No primary semantic duplicates were found.

The saved selected **inner** RMSE was 29.6319738791 offline and 29.7338300358 adaptive. Thus the adaptive selection was worse on this reused development split. These are neither outer scores nor a causal estimate of the effect of LLM intervention. Both runs attempted new branches from measured parents outside the top five; counting more trials alone is not evidence of better quality.

## Observed reasoning, execution and feedback

| Call / trial | Actual change or diagnostic | Inner result and subsequent evidence |
| --- | --- | --- |
| 1–2 / `t016_914becc3` | LLM authored and executed `building_age_proxy = Year_Factor - year_built`; parent `t009_74976f70` otherwise unchanged. | RMSE 30.952358 → 30.917603, utility +0.034755. Only feature-code hash changed. |
| 3 / `research_000` | LLM requested the code child versus clean parent on two secondary temporal splits. | Four fits; utility −0.020783 / −0.432924, mean −0.226853. Both folds contradicted the primary gain. |
| 4 / `research_001` | LLM explicitly acknowledged negative secondary evidence and requested `inspect_trial(t016)` to recover the code's meaning. | No training. The ordinary next request received the result, with an explicit missing-recipe marker; source code and its formula were not delivered. |
| Built-in / `t017_ec886bee` | From `t016`, changed leaves 31→127, minimum child rows 25→40 and regularization 2→10 together. | RMSE 30.866935, utility +0.050669 relative to `t016`. This does not isolate leaf count. |
| 6 / `t018_b2058a11` | LLM changed only residual loss fair→squared from `t017`, hypothesizing better alignment with RMSE and cold-slice errors. | RMSE 31.285794, utility −0.418860: the stated primary criterion failed. |
| 7 / `research_002` | Compared exact `t017` with `t016` on the same two secondary splits. | Four fits; utility +0.563134 / +0.299978, mean +0.431556. This supports that parameter package relative to `t016`, not the age feature relative to the clean recipe. |
| 8 / `t019_fd5e5c49` | After receiving the second tool result and the failed squared-loss trial, LLM changed only leaves 127→255. | RMSE 30.873034, utility −0.006099. LLM explicitly acknowledged that the earlier three-parameter change did not establish a leaf-count effect. |
| Built-in / `t020_5dc5aeec` | Added log-skew features and missing-count to `t019`. | RMSE 30.848826, utility +0.024208. |
| 11 / `t021_82dc9e38` | LLM used the failed leaf increase to propose reversing only leaves 255→127 while retaining `t020` features. | RMSE 30.886004, utility −0.037179: this conditional reversal also failed. |

The generated feature, parameter changes and diagnostic fits really executed. They were not merely proposed in prose. However, only one of four direct LLM trials improved its immediate parent on the primary split, and that feature's two secondary folds both worsened. Negative feedback prompted further controlled experiments, but did not remove the feature from the branch that ultimately dominated selection.

Both paired tools used primary-training rows only and excluded all 12,946 primary-validation rows. Their two expanding temporal folds are correlated, adaptive development evidence; sign consistency does not establish statistical significance. Tool results reached ordinary planning requests before final review. In particular, call 4 consumed the first negative pair and call 8 consumed the positive second pair. Merely delivering a payload is not successful feedback: calls 5 and 9 timed out, and call 10 returned no valid JSON; call 11 was a successful retry.

## Reasoning and tool limitations

The initial age explanation overstates the available semantics. The exact call-1 schema labels `Year_Factor` with unit **«код года»** and `year_built` with **«год»**, yet the hypothesis says their difference expresses building age. It did not establish the code's calendar mapping or scale. Consecutive annual codes could yield age plus a constant, so this is not proof that the numerical feature is useless; its interpretation and measured utility must be evaluated separately. The two secondary failures provide separate measured evidence against the tested feature recipe.

The inspection action did not achieve its stated aim of recovering generated-code semantics. Calls 5 and 6 received an explicit `recipe_missing` entry and a successful-parent override route for `t016`, but neither its source code nor formula. This preserves an honest executable recovery path while leaving the semantic uncertainty unresolved. Exact-or-missing context compliance is not the same as a useful inspection answer.

The final review received only `research_002`; the older negative `research_000` was omitted under bounded context. It accurately limited the surviving positive comparison to its tested pair, but did not revisit the original age-feature claim or its failed comparison with the clean parent. This is a remaining limitation of evidence retention, even though the final scalar-citation contract passed.

Two individual secondary fits were repeated: `research_000_f0_candidate` / `research_002_f0_baseline`, and the corresponding fold-1 pair. They have equal semantic fingerprint, split hash, effective configuration, seed 20261025, eight threads and 150-second cap; scores and best iterations also match. Repetition added approximately **3.973 seconds**. The research questions were different, but their shared baseline fits were not reused. These research repetitions are separate from the absence of primary semantic duplicates.

## Context, reserved review and selected ancestry

All twelve saved request payload hashes passed the independent auditor; all 27 visible-recipe observations matched. An additional read-only check compared 24 delivered regression-diagnostic subsets with their recorded source trials: zero mismatches. Maximum recorded request content was 17,977 characters under the 18,000-character setting. Per-class checks do not apply to regression.

The held final call survived two timeouts and the invalid-JSON retry. Call 12 actually reviewed evidence after 72 primary trials, used 9,708 completion tokens and returned in approximately 59.6 seconds. Total charged output was 46,419 / 64,000; timeout usage remains estimated rather than measured. Review status was **accepted**: 17 / 17 claims passed, and the independent auditor separately confirmed delivered-ID validity, required-ID coverage and required-fact coverage. Valid comparison-only IDs were accepted. The latest primary trial was visible through a comparison, without its full record; the latest LLM trial and research result were visible. Acceptance does not verify free-form causal reasoning and did not change selection.

Final adaptive members were `t044_795bb5a5` (0.64), `t029_7af5460c` (0.20), and pure built-in `t060_84196944` (0.16). The first two descend from the authored-code `t016` and failed direct leaf-change `t019`; together they account for 84% LLM ancestry. The squared-loss `t018` and reversal `t021` have no selected descendants. No ancestry was unresolved. Structural ancestry does not establish that any individual LLM change caused an improvement.

The typed endpoint is exercised by successful ExtraTrees trials `t054_86ebaca3` offline and `t062_86ebaca3` adaptive: requested `max_features=1.0` remains a float in the recorded effective configuration. This pair does not exercise an explicit HistGB endpoint repair or a count-versus-fraction pair. All primary model trials succeeded, so the new latest-execution-failure block was **not exercised**; absence of a failure is not a live PASS for its recovery behavior.

Each mode completed three full refits. In each, the publication guard rejected two inferior partial-member replacements before publishing the complete selection. This is a live trigger of the guard using unchanged inner predictions, not a measurement of full-refit hidden-test quality.

## Evidence

Machine-readable [pair summary](behavior_audit_original_regression/pair_summary.json) contains trial changes, numeric diagnostics, repeated-fit execution identities, ancestry, review checks and source SHA256 hashes. Its SHA256 is `b3db0f68e309e8a504cd9e59012a5b58a31249a87d57f73f5c00d6eb9837d8d4`. Independent per-mode outputs: [offline](behavior_audit_original_regression/offline/behavior_audit.json), [adaptive](behavior_audit_original_regression/adaptive/behavior_audit.json); both have zero evidence-read errors.

Frozen archive SHA256: `9d84250104f060de0f0ee6aa362a43840dbfd1b06cdca885449ecfba8bfa8765`. Auditor schema 2 SHA256: `2b9e32ac5a0bda8c298ef67349e257c9aa6adfc8d853f63159912a1d833890fc`. Final review request-payload SHA256: `50c7d7dfc3b190bd1f14bb047e73cf7126e3920400517aaa57102a4254c8d2d4`.
