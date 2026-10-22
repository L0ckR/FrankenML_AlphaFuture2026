# V20: measured decisions across tasks

V20 is an experimental extension of V19 rev2. Its intended outcome is a generic LLM agent that improves on an independently run automatic pipeline. Implementation checks alone do not establish that outcome. The frozen comparison and its results must decide it; a universal improvement guarantee is not justified.

The runtime still uses only the original `requirements.txt`. Its SHA256 is `9173b0388532fbd2a709e4f4b3029e3b9ccab685fce43a85261ffa1ba95efbe6`. No dataset-specific branches, trained weights, source data, identifiers or target formulas enter the submission.

## What changes in the agent

The existing inspection and transformation tools remain available: feature distributions, missingness, tails, unseen categories, text statistics, error slices, exact generated-code retrieval, train-fitted transformations and paired recipe comparisons. V20 changes how their results affect subsequent decisions.

`frankenml_decisions.py` reconstructs an exact-recipe state from trusted primary records and paired worker receipts. The states are untested, primary only, secondary confirmed, rejected and inconclusive. A supervised recipe is secondary confirmed only when every planned paired fold completed with matching recipe, split, metric and resource identities, and every utility gain is strictly positive. A looser LLM acceptance claim cannot override this rule. A later comparison against an easier baseline cannot erase earlier contradictory evidence. A changed descendant needs its own evidence; there is no blanket ban on its model family or generated program.

The planner receives bounded decision hints linked only to facts present in its actual request. Hints use spare context space and cannot displace required negative evidence or exact inspected code. A second packing pass reconciles their fact references. Source hashes and omission counts distinguish the visible subset from the complete run history. Repeated navigation prose is shortened before protected evidence when the context is tight.

Once half the primary iteration budget has passed, an improved LLM contender can receive one automatic paired check. This requires a remaining primary iteration, an available ordinary planning call, an empty proposal queue and protected time for feedback and another fit. Its result is returned to the planner while revision remains possible. At the end, at most two leading LLM contenders are considered for any remaining eligibility checks before final review. All requested and automatic secondary fits share a hard cap of eight physical attempts, including failed workers; exact cached fits do not spend another slot. These checks consume the same wall budget as search and refit.

## Supervised selection

For regression and classification, a label-blind reservation is constructed before adaptive target summaries, priors and training. Declared groups and exact-predictor components stay together. Temporal reservations use future rows, and the primary training/validation split is rebuilt entirely within earlier development rows. The engine checks strict training < adaptive validation < confirmation order on the same time column. Class vocabulary is the task's output schema; target counts and other label summaries use search training rows only.

Small or inseparable reserves remain unavailable; the assignment is not rerolled to obtain favorable labels. If a proposed temporal development split becomes invalid, confirmation is abandoned before any model score, LLM search is disabled and the original automatic split is used with an explicit reason. No sealed comparison is claimed for that fallback.

The automatic anchor is selected from models whose resolved ancestry is entirely builtin. It retains diverse-family pools and the materialized incumbent as alternatives. This pool exists within the current run and is **not** the counterfactual result of an independent LLM-off run.

Only exact secondary-confirmed LLM ancestry can enter a final challenger pool. Both the challenger and anchor have their members, weights and postprocessing locked before confirmation labels are read. One paired bootstrap compares the original task metric using whole components or chronological blocks; all requested resamples must be valid. Insufficient support, mixed evidence, nonpositive lower gain or an unavailable reserve keeps the anchor. These conditional diagnostics are conservative evidence, not a distribution-free guarantee.

Confirmation decisions never return to adaptive search. The consumed state is set before label evaluation, so a publication error cannot reopen the comparison. Full refit uses the exact locked composition. An incomplete or unaffordable refit leaves its already trained validation-model artifact intact instead of publishing a changed blend.

## Other tasks and practical limits

Ranking retains its separate reserved-query comparison. Clustering uses its declared fixed feature geometry; geometric quality does not establish agreement with unseen semantic labels. Anomaly exploration remains label-free and cannot observe ROC AUC during training. Neither route is falsely promoted by the supervised decision helper. External unsupervised results are reported separately.

The LLM is not fine-tuned by this change. It learns within a run through measured feedback, retained failures and revised hypotheses. General procedures are encoded in its reusable tools and research instructions, not in dataset recipes.

A three-hour ceiling does not imply three hours of useful work: the primary fit cap, deduplication, provider limits, refit reserve or exhausted hypotheses can stop a run sooner. API attempts, received responses, physical fits, cache reuse, actual time and failures must all be reported. A provider failure with a valid automatic output is technically different from a successfully received LLM treatment.

The seven-source, two-seed comparison in [the protocol](V20_AGENT_COMPARISON_PROTOCOL.md) is intentionally allowed to find losses or no benefit. It includes four previous-release offline controls so a changed validation scheme cannot quietly weaken the baseline and manufacture an LLM gain. Public benchmark scores, even if positive, do not establish Kaggle Grandmaster ability or 30+ hackathon points.
