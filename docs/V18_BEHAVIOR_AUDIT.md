# Audit saved v18 behavior

Run after or during the frozen suite:

```bash
python3 scripts/audit_v18_full_budget.py \
  --root experiments/v18_rev2_full_budget_20261021 \
  --output-dir experiments/v18_rev2_full_budget_20261021/behavior_audit
```

For one executor run, use `--run-dir PATH` instead of `--root`. The command reads an explicit list of saved JSON/JSONL artifacts. It never imports production/runner code, fits models, calls an API, or opens CSV predictions, NPZ arrays, manifests or evaluator labels. Source evidence is unchanged; its hashes and the auditor hash are included in the generated JSON. The Markdown is a compact index, not the complete audit.

Interpret the fields separately:

- Search: expansion scans and selections show the new mechanism was exercised. A child whose measured parent ranked below fifth shows an actual broader branch; an attempted fit, a successful fit, a positive inner gain and a selected descendant are different outcomes.
- Context: full recipes must exactly match the recorded effective configuration. Explicit omission with an exact-parent retrieval contract is acceptable; silently shortened recipes fail. Per-class checks concern the retained weakest-class subset and its numerical support/precision/recall/F1, not retention of every class.
- Budget/review: request budgets are logged after incrementing calls, before charging the response. The audit checks this convention, held calls and the soft token admission threshold. A review method attempt, HTTP attempt, valid response and accepted evidence are reported separately. Provider-default output limits can still overshoot the soft reserve.
- Research: each result lists later calls that actually contained it, including normal feedback before review and visibility in the review. Receiving a negative result does not establish that the explanation understood it.
- Contribution: direct LLM trials and structural LLM ancestry weight are separate. Parent gains reuse adaptive inner validation; ancestry weight does not identify causal benefit.
- Refit: guard events show rejection was exercised. No rejection means the path was untriggered or uninstrumented, not that a live test passed. Publication comparisons use unchanged inner predictions and cannot prove full-refit hidden quality.

Missing payloads, missing instrumentation and unstarted runs remain `not_observed`; old artifacts cannot prove a v18 fix. An accepted scalar-citation review does not verify free-form reasoning. Outer scores, when separately evaluated after the suite barrier, must be reported alongside this behavior audit without presenting either as proof of SOTA or platform points.
