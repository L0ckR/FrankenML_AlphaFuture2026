# Original V19 classification: inner-only failure and behavior audit

**The pair completed naturally, but the enclosing old V19 study is `incomplete_infrastructure_aborted` and must not receive outer evaluation.** Both wrappers report technical PASS. This does not establish a functioning adaptive planning/review loop: `toolkit_on` recorded 31 planning `TypeError` events and one final-review `TypeError` after its initial hypothesis and coder responses. The remaining fresh cases and references were never started, according to `technical_abort_completed.json`.

This audit reads saved JSON/JSONL only. It does not import current agent code, read CSV/NPZ/models/prediction values, call an API, fit models, or evaluate outer labels. The current source may already contain the revision; the evidence here belongs to the original frozen archive below. Original-task development splits were previously exposed in earlier work and are not an unseen benchmark.

## Identity and comparability

- Frozen old archive: `01fe8383623da0db0f213fcad726e9d93424f7156fa0f60c1251ab61f87fca2f`.
- Plan SHA256: `419c5e44dd0ee2ae4f8f402518c978c82e27c83921eea9081e7be2716406f0cf`.
- Schema-3 auditor SHA256: `b31308e185572f792cb986d7d154102c62e71abecb99589d9a5c7e652f1cf1ee`.
- Both runs used 10,620 seconds, 72 primary trials, 8 threads, 12 API calls and 64,000 output-token budget ceilings. The primary-training/validation counts were 59,687/14,822; all 10 classes were represented and logged duplicate-group overlap was zero. Full refits used 74,509 rows.
- The first **nine** primary effective recipes, inner scores and split hashes are exactly equal across arms. They diverge at the first LLM-directed trial; that initial identity does not remove later stochastic API differences.
- Requested and worker-reported toolkit flags agree for all saved workers: off = 72 primary + 8 secondary + 3 refit; on = 72 primary + 0 secondary + 3 refit. No mismatched/missing flag was observed.

## Execution counts and planning failure

| Observation | Toolkit off | Toolkit on |
|---|---:|---:|
| Wrapper wall time | 3,809.726 s | 2,156.459 s |
| Primary attempted / successful | 72 / 72 | 72 / 72 |
| Direct LLM primary trials | 6 | 1 |
| Physical secondary fits / successful | 8 / 8 | 0 / 0 |
| Full refits / complete | 3 / 3 | 3 / 3 |
| HTTP calls / schema-valid responses | 11 / 9 | 2 / 2 |
| Successful planner responses | 8 | 0 |
| Successful coder responses | 0 | 1 |
| API timeout responses | 2 | 0 |
| Local planning `TypeError` events | 0 | 31 |
| Final review | accepted, call 11 | local `TypeError`, no HTTP request |
| Observed output tokens / charged budget | 51,469 / 57,869 | 4,025 / 4,025 |

Off timed out on hypothesis call 1 and planner call 8, then continued; the unknown usage was charged conservatively. On completed hypothesis call 1 and coder call 2, then failed locally before a planner request/context could be logged. Its 31 `llm_degraded` events span elapsed 624.884–2,063.789 seconds; `llm_review_failed` occurs at 2,099.262 seconds. The report shows 31 planning rounds, zero enqueued ordinary proposals and ten unused calls / 59,975 output tokens. The missing review was not caused by exhausting those budgets.

The saved event payloads identify the exception type only, without a stack trace. The separate, hashed `technical_abort_decision.json` records the independently reproduced NumPy `int64` canonical-JSON failure as the suspension reason. This audit does not reconstruct Python scalar types from JSON or claim an independent reproduction. It also distinguishes the local failure from an API/provider error.

The old runner's technical/adaptive gates passed because genuine initial responses, one executed feature trial and measured-parent evidence existed. That evidence is weaker than successful feedback about the generated child followed by another planning decision. No post-child planner response or final review was delivered in the on arm.

## Actual decisions and negative evidence

On's initial proposal used visible weak-class recall and high-loss slices to add the binary conjunction `service == '-'`, positive packet count and `sbytes / spkts >= 100`. Coder output produced `generic_service_large_packet`; the saved effective diff for `t009_24f75c4e` changes only the executable code hash. The primary parent delta is +0.0009155364. This adaptive inner comparison supplies no outer or causal conclusion. After the fit, local serialization failures prevented the proposed inspection, durable-memory, ablation and secondary-validation loop from being exercised. All new-tool request/result counts are zero. Therefore zero adverse-memory delivery here must not be interpreted as a successful memory test.

Off used the pre-existing planner and pair-validation tools:

1. Stronger XGBoost class weighting (`t009`, 0.5 → 1.0) lost 0.0164260 against its parent.
2. It checked a builtin HistGB weight change (`t010`, 0.5 → 0.65) against `t008` using two paired secondary folds. `research_000` had gains −0.0068495453 and −0.0080751409 (mean −0.0074623431). Calls 4 and 5 received and correctly cited contrary scalar evidence.
3. Call 4 returned to the 0.5-weight parent and introduced two categorical interactions (`t011`), gaining 0.0048728137 on the primary split. `research_001` compared that recipe to `t008`: both secondary folds improved (+0.0071615718 and +0.0057534303). Neither action declared a machine-readable acceptance criterion; their free-form criteria are not machine-evaluated.
4. Subsequent LLM trials tested weight 0.65 on the interaction recipe (negative), a third interaction (negative), 31 → 63 leaves (positive primary delta), then 63 → 127 leaves (negative). Exact parent diffs and hypotheses are in `case_details.json`.

Eight physical secondary fits were performed, with zero cache reuse: the same two baseline recipe/split/settings identities were trained again in the second action. These are real repeated secondary executions, separate from primary semantic duplicates (none found). Caching was disabled in the off control.

The final off review received `research_001`, but the earlier negative `research_000` was no longer present. Its latest LLM trial `t016` was visible without its direct parent's score, so the review explicitly left that parent comparison unresolved. All 52 structured citations across the off responses matched delivered facts; the final review's 15 claims passed. This validates scalar citation fidelity, not free-form causal reasoning, retention of all adverse history or generalization. The on arm had one valid structured initial citation and no final review.

## Selection, ancestry and refit

Off selected two builtin models plus the direct LLM interaction trial with weight **0.2016**. No generated code or fitted-transform configuration was present. On selected three records marked builtin, so its direct LLM weight was zero; however, the 0.81-weight member `t052_c8228593` is a recorded descendant of `t009_24f75c4e` and retains the same executable code hash `c5ae8a6e01745382aca06667983c768433c56b60c6cdacecb691ace54d273d9a`. Its **LLM ancestry weight and actual code-bearing weight are both 0.81**. The other two members contain neither that code nor an LLM ancestor. Forty-five primary on recipes contain the code; one sandbox execution was cached and applied across those recipes. This is retained implementation ancestry, not proof that the feature caused a benefit.

Each arm rejected two partial-refit publications that would have lowered the saved inner ensemble utility. After all members completed, all six refits used all 74,509 training rows, zero validation rows and their exact fixed iteration counts: off 324/379/128; on 45/9/400. No cooperative deadline stop or incomplete iteration contract was reported. The runtime reports full refit complete; no prediction file was opened by this audit.

The earlier HistGB endpoint regression did not recur: all 36 off and eight on HistGB records saved `max_features: 1.0` as a float and completed successfully. No model-worker failure occurred. That successful execution is distinct from the new planner-memory failure.

## Artifacts and limits

- `toolkit_behavior.json` / `.md`: schema-3 independent audit, with per-file hashes, tool delivery/citations, physical-fit accounting and completion scope.
- `case_details.json`: supplementary event counts, exact saved parent diffs, initial-prefix identity, worker flags, selected ancestry, refit contracts, abort sidecars and their hashes.
- `collect_inner_details.py`: JSON-only supplementary extractor; no agent-module import or training.

Both natural receipts are preserved. The old study remains incomplete and excluded from outer evaluation. These findings motivate the separately frozen revision and full rerun; they do not estimate the toolkit's quality, compare hidden predictions, or validate that the revision fixes the behavior before that new study runs.
