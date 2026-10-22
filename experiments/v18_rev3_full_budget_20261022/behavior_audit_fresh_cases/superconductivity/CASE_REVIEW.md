# Superconductivity: completed inner behavior audit

Both arms completed naturally with passing harness receipts. This report uses saved inner JSON/JSONL evidence only; no prediction files, outer labels, extra model fits or API calls were opened or executed. See [case_findings.json](case_findings.json) for exact identities and hashes and [behavior_audit.json](behavior_audit.json) for the schema-2 audit.

| Recorded outcome | Offline | Adaptive MiniMax |
|---|---:|---:|
| Wall seconds | 1408.817 | 2972.467 |
| Successful primary trials | 72/72 | 72/72 |
| Secondary model fits | 0 | 4 |
| Complete final refits | 3/3 | 3/3 |
| Selected inner RMSE | 9.009634286 | 9.017872121 |
| API attempts / successful responses | 0/0 | 11/10 |
| Rejected inferior intermediate refit publications | 2 | 2 |

Both used the same declared-group inner split (`c3121103f5c29388fb68e2e8`), with 13,709 training and 3,395 validation rows. `material_group` was excluded from the 81 predictors. Saved group/component/duplicate overlaps are zero. Runtime receipts record the fixed 10,620-second ceiling, eight threads, the prescribed CPU partition and 26,000 MiB. These are development scores; the difference does not establish outer quality.

The LLM executed a generated entropy feature, examined residual slices, requested a matched secondary comparison and retrieved an older trial. Six direct LLM trials trained successfully; only one improved its immediate primary parent. The generated-code experiment `t009_a2f836f9` worsened RMSE from 9.154494171 to 9.190940657, and subsequent feedback explicitly acknowledged this negative result. The final ensemble has structural LLM ancestry weight 0.6265 through its ExtraTrees branch, but no selected member retains generated Python. Parent/reference ancestry is not causal attribution.

The secondary check of `t011_f73450d8` against `t010_56ffd128` produced utility gains +0.036175757 and −0.491145690 (mean −0.227484966). All four secondary fits succeeded on primary-training-only group-disjoint folds. This mixed negative evidence reached ordinary planner calls 5–8; call 5 timed out after 180.05 seconds, and later calls recovered. The final request delivered only `research_001`, the later inspection, and no secondary-validation scalar facts. Final review was accepted under an independent delivered-ID/citation audit, but this acceptance does not mean all prior adverse evidence remained visible.

A real experimental-control problem remains in the frozen run: `t014_1dc6781c` claimed a log-target-only change while also replacing an existing ratio input with absent `wtd_fie`, reducing fitted ratios from nine to eight. Its large negative delta therefore cannot be attributed solely to the target transform. The raw requested/effective parent diff records the combined change. `t015` and `t016` also rewrote inherited ratio lists while describing additions. These observations motivate generic reference validation and exact parent overrides in a separate candidate version; this run was not changed.

The rev3 numeric-type fix was exercised successfully: requested `max_features=1.0` remained a float and trained. Both arms also exercised the publication guard: one- and two-member intermediate refit subsets were rejected because their unchanged inner predictions were worse than the incumbent; all three complete refits were eventually published. These are execution checks, not hidden-test-quality claims.

The adaptive run observed 60,881 completion tokens and charged 64,081 against the 64,000 soft budget, including a 3,200-token unknown-usage charge for the timeout. The reserved final review reached the provider and succeeded. No primary execution failed, so latest-failure delivery was not exercised. CSV/order/hash checks are reported from saved harness evidence; this auditor did not inspect prediction bytes.
