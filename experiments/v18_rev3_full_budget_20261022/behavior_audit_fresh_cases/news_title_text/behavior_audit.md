# Saved-run behavior audit

Read-only audit of recorded inner evidence. No outer labels, predictions, model fits or API calls are used. An attempt, accepted citation, selected ancestry and measured quality gain are different outcomes.

| Case / mode | Status | Beyond-top5 attempts / positive inner gains | Exact context | Review HTTP / accepted | LLM ancestry weight | Refit guard triggers |
|---|---|---:|---|---|---:|---:|
| news_title_text / offline | completed | 54 / 15 | not_observed | 0 / False | 0.000 | 2 |
| news_title_text / adaptive | completed | 41 / 16 | observed_pass | 1 / True | 0.000 | 2 |

`not_observed` is not a live pass. An untriggered guard is not proof that its rejection path worked. A final review can be attempted without reaching the provider; accepted scalar citations do not verify its free-form explanation. LLM ancestry is structural, not causal attribution. Inner gains are adaptive and do not establish outer gains.

Runtime receipts and full refits establish execution evidence, not a quality improvement. Review ID scope, scalar citation correctness and required recent coverage are audited separately. The latest failed execution is checked against saved requested/effective recipes, including numeric types and explicit missing-recipe hashes; absent instrumentation is not a passing demonstration.

See the JSON for exact artifact hashes, per-call checks, class-diagnostic retention, research feedback chronology, ancestry, stopping evidence and refit outcomes.
