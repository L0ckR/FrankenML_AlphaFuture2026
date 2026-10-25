# V26: V25 selection and budget repairs

This candidate is built on the exact V25 rev2 context64k source. It changes nine Python modules, not model families, dataset names or handpicked parameters. No new package is added. The submission contains only flat `.py` files, including the embedded reference tokenizer; it does not download models, tokenizers or dependencies at execution time. The only intended remote service is the configured competition LLM endpoint.

## V22 versus V25

| Mechanism | V22 | V25 rev2 | V26 candidate |
|---|---|---|---|
| Search | Count-limited; max primary 200, secondary 8 even when larger settings requested | Wall-time orchestration and larger emergency limits | Same, with measured finalization reserves and useful residual search |
| LLM transport | Synchronous | Async available; release default synchronous | Async release default |
| Context | Legacy 18k-character payload cap | Embedded Qwen reference tokenizer, 65,536-token admission with 8,192 reserved reply tokens | Preserved |
| Cheap hypothesis tests | Full fits and research comparisons | Subset screening before full fit | Skip statistically infeasible or unaffordable subset pairs before fitting; abort after failed baseline |
| Coarse temporal confirmation | Infeasible bootstrap can exclude every LLM candidate | Same defect | Conditional future-period comparison, supported by exact earlier rolling evidence; no fabricated confidence interval |
| Macro F1 confirmation | Dense bootstrap work estimate can reject without any draws | Same defect | Exact grouped sufficient statistics for hard-label metrics |
| Ensemble | Final top-eight/diverse-family pools and already materialized incumbent | Same | Persist sparse complementary champion during search, alongside final pools |

The old model backends and final-selection modules did not become weaker simply because orchestration changed. Prior diagnostic runs do show changed exploration and selected compositions. They do not isolate a causal effect of async or screening. V19's strong regression recipe remains in the later general portfolio, and its LLM ancestry must not be confused with a direct `origin=llm` weight of zero.

## Repairs and limits

1. Reserve future confirmation rows using X-only time semantics. Development training, profiling, primary validation and earlier rolling checks exclude them. If too few periods exist for a block bootstrap but at least three development periods remain, require a strictly positive exact-recipe earlier rolling comparison and improvements in aggregate and each reserved future period. Generated code requires a matching code ablation on those earlier folds. A single future period supports a conditional check only, not statistical independence or a confidence interval. Explicit CV requests still require all requested folds; an implicit upper bound of two diagnostics can use every one actually feasible historical pair.
2. Bootstrap hard-label metrics from per-unit support, predicted-count and true-positive statistics. Preserve complete groups, paired seeded draws, class-coverage rules and the exact metric. Probability metrics retain their existing path. Bound the actual sufficient-statistic computation rather than a redundant dense probability calculation.
3. Update a sparse champion on primary-validation predictions after each admissible result. Each update compares its unchanged incumbent, a new singleton, blends and bounded member replacements. Only active predictions plus the new contender are copied. Eligibility revocation rebuilds the pool; rejected LLM ancestry cannot persist in cached weights. No confirmation labels enter this adaptive cache.
4. Reserve measured time for attainable selected compositions, review and the actual pending final-check queue. Never dispatch an incomplete final pair when fit slots are insufficient. Keep active LLM reservations, and spend genuine residual time on affordable builtin work while rechecking admission for a full LLM cycle. Screening failures or insufficient evidence promote the full trial rather than claiming quality improvement.

The strongest measured builtin baseline remains available even when its full refit is unaffordable: retain its already trained predictions and explicitly report incomplete full refit. Cost alone must not replace that baseline with a measured weaker cheap model. New LLM challengers still require an affordable complete refit before the sealed comparison.

All cost estimates remain estimates. All adaptive primary-validation scores can overfit. Sealed confirmation is opened for at most one locked supervised challenger comparison. All quality claims must come from the separately frozen live-LLM comparison, not these synthetic tests.

## Comparison

The comparison includes exact V19 runtimefix, V22, V25 rev2 control and V26, on two originals and two fresh tasks. Every attempt has the same one-hour ceiling, seed, outer task, cheap MiMo endpoint, 8 logical CPUs and 24 GiB aggregate memory limit. Version-specific inner policies and legacy hard clamps are reported explicitly. V25 and V26 use async; V19/V22 use their original sync implementation. The host runs two disjoint CPU pools.

The new tasks are SGEMM runtime regression and official by-date 20 Newsgroups text classification. Sources, sampling, split rules, archives and the global winner rule are frozen before fitting. Outer labels are opened only after all sixteen terminal receipts. One global release is selected; no dataset-specific dispatch or tuning follows from the held-out scores. A technically valid live-LLM attempt must include a valid response, an executed novel LLM proposal, and a later valid request carrying measured feedback. Positive final LLM weight is not required.
