# Proposed review-contract correction after the frozen suite

No source, tests, frozen evidence or review status is changed by this proposal.

The completed adaptive original-regression review was correctly rejected for the unknown fact `t070_9878530b:parent_comparison.utility_delta`: the delivered ID was `t070_9875530b`. The numerical value matched, but exact identifiers must remain strict. The same response exposed a separate contract mismatch: fact citations from visible parent comparisons are permitted, while their trial IDs are rejected in `reviewed_trial_ids` because that validator currently only scans full `evidence` records.

After the entire frozen series, define one explicit set of visible trial IDs from the **actual final delivered payload**, using trusted schema fields only:

- `evidence[].trial_id` and delivered measured-parent/experiment records;
- `parent_comparisons[].parent_id` and `.child_id`;
- delivered `research_results[].action.trial_id` and `.baseline_trial_id`, plus delivered experiment/parent trial IDs where present.

Keep research result IDs in their separate reviewed-research namespace. Do not recover omitted IDs from full history, raw disk records or undelivered facts, and do not treat arbitrary strings in prose as identifiers. Allowing a delivered ID in a reviewed list must not authorize a fabricated fact for that ID: fact citations remain restricted to the exact delivered `observed_facts` catalogue.

Compute three independent checks and require all three for acceptance: (1) all structured claims pass strict typed-value/fact-ID validation; (2) every reviewed ID belongs to its delivered namespace; (3) every required latest trial/tool ID is listed and cites an available fact. Do not initialize required coverage from the validity of unrelated extra IDs. Report `required_evidence_covered=true` even if another gate rejects the review; retain its overall rejected status.

Keep exact unknown-fact rejection, including the 5 → 8 typo from this run. Do not silently repair IDs, use fuzzy matching or relabel this frozen review as accepted. The present required IDs were actually covered, but that alone was insufficient for acceptance.

Future focused checks should cover comparison-only and research-action-only IDs, truly omitted IDs, an unrelated invalid extra ID with valid required coverage, exact numeric value paired with a mistyped ID, and context trimming. Expose full-record visibility separately from comparison-only visibility in future audit output. Those are proposed checks, not tests executed during this frozen series.
