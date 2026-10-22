# V19 rev1 PriceRunner: completed inner behavior audit

Both arms completed naturally with harness PASS and valid full refits. **Toolkit-on final review failed:** its first review response was not valid JSON, and the retry timed out. Technical completion does not make that review accepted. This report examines execution and saved evidence only; it does not consult external quality results or open underlying tables, prediction arrays, models or evaluator labels.

## Identity, split and actual text representation

The frozen archive is `6cd14f55c8beaaadb21b7d63b8657c09152f953aa6e9c2d8e4fb03cee45385a4`; plan SHA256 is `8a25aab3be8b3f2c9e61ae6170d60dbd46e4ba0b0e09bbb20027c844fd0ffd45`. The current schema-3 auditor and all read evidence hashes are recorded in `toolkit_behavior.json` and `case_summary.json`.

The first **12** primary effective recipes, inner scores and split identities match across arms. The recorded inner split uses 6,970 training and 1,724 validation rows with all ten classes. Declared `product_group` plus exact-predictor duplicate components produce 2,529/636 train/validation groups; logged group, component and duplicate overlaps are zero. Model feature metadata contains `product_title`, `merchant_id` and actual generated columns, excluding the grouping column.

Text representation was fitted, not merely requested. `text_linear` metadata records word TF-IDF n-grams 1–2, and the successful character-aware branch also uses `char_wb` n-grams 3–5. Primary vocabulary fitting uses 6,970 training-feature rows; a standard primary character-aware configuration has 10,390 word and 30,000 character entries. Full-refit vocabularies use all 8,694 training rows, with 12,340 word and 30,000 character entries. Merchant categories and generated numeric/categorical columns accompany sparse text. No vocabulary was fit on validation/test rows according to the saved fit metadata.

The on Extra Trees member has two tabular inputs and category-cardinality metadata for title/merchant, with no `text_encoding`/TF-IDF block. Thus the selected on ensemble mixes a genuine sparse-text model with a tabular tree model; its entire weight must not be described as TF-IDF.

## Counts, budgets and review outcome

| Observation | Toolkit off | Toolkit on |
|---|---:|---:|
| Wall time | 1,225.521 s | 1,091.271 s |
| Primary trials / successful | 72 / 72 | 72 / 72 |
| Direct LLM primary trials | 7 | 3 |
| Physical secondary fits / successful | 8 / 8 | 0 / 0 |
| Full refits / complete | 1 / 1 | 2 / 2 |
| HTTP attempts / valid responses | 12 / 12 | 9 / 6 |
| Observed output tokens / charged budget | 59,693 / 59,693 | 44,693 / 51,093 |
| Final review | accepted, call 12 | unavailable_or_invalid, calls 8–9 |
| Selected direct LLM / recipe ancestry weight | 1.0 / 1.0 | 0 / 0.65 |
| Selected actual generated-code weight | 1.0 | 0.65 |

All 21 saved context payload hashes reproduce. Requested and reported toolkit flags agree for all 155 workers (off 72+8+1; on 72+0+2). No local `llm_degraded`, serialization error, model-worker failure or duplicate primary semantic execution was observed.

On call 7 was a planner timeout after 180.004 seconds. Call 8 consumed a measured response but parsing failed with `No valid JSON object or list in response`. Call 9 was the allowed review retry and timed out after 48.217 seconds. These are two API timeouts and one response-schema failure, not three local code failures. No valid on review analysis or verified review citations exist. Off has 47 valid structured citations overall; on has 13 from its successful earlier responses. Neither count validates uncited reasoning.

Both searches reached the 72-primary ceiling well before the wall ceiling. Off used all twelve API attempts. On retained three calls, but insufficient conservative output reserve blocked another research chain. The review method was attempted; the failure file's embedded budget snapshot must not be mistaken for proof that no review HTTP occurred.

## Generated features and exact code inspection

Off generated four binary title indicators: fridge-and-freezer, fridge-only, freezer-only and neither. They were actually passed as numeric columns beside TF-IDF and merchant one-hot features. Its program SHA256 is `3647b40469911b462afef34c746e7f92f4f4320ce032433e860b5e6e28ed33ac`. On generated the analogous four-level categorical `refrigerator_scope`, with a pattern covering `fridge|refrigerator` and `freezer`; its SHA256 is `bbe29ed854b7f58d252a9fc3e0878b5af8461b7924e7f3f9fd83a196a5cd4ac2`. These are row-wise string operations; neither program learns state from labels or a data batch.

On call 3 explicitly requested `inspect_trial(t012_2f1f8db8)` before interpreting the code. `research_000` returned all 532 characters / 11 lines. The exact untruncated source and source/page hashes were preserved in calls 4–9, including both unsuccessful review attempts. The six delivered pages match the saved tool result and actual executed source byte-for-byte. Successful later hypotheses refer to the returned categorical column. No secondary ablation followed; code retrieval is not a causal validation of that feature.

Neither arm proposed or executed the new `fitted_transforms` configuration. Standard TF-IDF/category preprocessing still has training-fitted state; that is distinct from the new explicit transform tool. No `inspect_data`, `inspect_errors` or atomic-code-delete action was used here.

## On: feedback, unsupported cross and missing rejection delivery

The generated-code trial `t012` improved its primary parent by +0.0020113613. Call 4 changed only weighting 0 → 0.25, yielding `t013` and a further +0.0002881706. Call 5 increased weighting to 0.5; `t014` declined by −0.0003848462. That latest negative parent comparison survived in protected memory and was delivered in calls 6–9; call 6 correctly cited its negative delta. Later failed responses do not count as successful interpretation of it.

Call 6 requested a categorical cross between `merchant_id` and the existing generated `refrigerator_scope` in `text_linear`. The saved effective configuration has no such operation; the normalized proposal equals the `t013` recipe exactly. The engine recorded `seen_duplicate` with `semantic_change:false` and prevented another fit. The proposal therefore did not test the claimed merchant–scope interaction.

The rejection was **not** returned to the subsequent LLM contexts: `recent_proposal_rejections` is empty in calls 7–9 despite the saved engine rejection event. The schema-3 auditor's planner-rejection counter is also zero because the rejection exists at the engine stage; the supplementary JSON preserves both stages. This is a real feedback/instrumentation limitation, not evidence that the rejected model ran or that the LLM understood the reason. No frozen source or run outcome was changed to address it.

On has no secondary comparison, so its memory's adverse-secondary count of zero is accurate and does not exercise retention of a negative secondary result. It does exercise retention of a negative latest primary LLM delta.

## Off: negative secondary comparisons and later selection

Off `t012` initially gained +0.0033586504 on the primary split. Call 3 compared that exact code-bearing recipe with the no-code `t001` on two paired primary-training-only secondary splits. Gains were −0.0039156616 and −0.0037617662, mean **−0.0038387139**. Calls 4 and 5 received and cited the negative scalars. Call 4 returned to no-code `t001` and tried mild weighting; its primary gain was +0.0005540630. The second paired comparison was again negative on both folds: mean **−0.0010558425**. Call 6 cited that result. Both tools used free-form criteria, without a declared machine-evaluated acceptance object.

Eight physical fits occurred, including retraining the same two baseline recipe/split/settings identities in the second comparison. This is expected execution without the on-side individual-fit cache, not repeated primary trials.

The earlier generated-feature negative result disappeared from direct context after call 5; the second negative result disappeared after call 8 when `inspect_trial` became the latest direct tool result. Final review saw only that retrieval. It did not receive a durable adverse-secondary memory in the off control, and did not mention these two paired losses. Its statement that retrieval is not independent replication is correct, but it does not constitute a review of all prior adverse evidence.

Later off trials returned to the code-bearing recipe and tested `text_min_df` 1 and 3 (both worse), moderate weighting (neutral), C=8 (small primary gain) and C=16 (neutral). The selected direct LLM member is the C=8 model `t017`. These are adaptive primary results; the earlier secondary losses do not establish the effect of code under the changed C=8 setting, and no new matched secondary comparison established its benefit there.

## Selection and full refit

Off planned and completed exactly one member, `t017_03e3101e`, weight 1.0: direct LLM origin, LLM ancestry and executable code are all present. Its full text solver converged at 105 iterations within a 133-iteration cap. On planned and completed exactly two members: text model `t019_b3f42817` at 0.65, with generated code and LLM ancestors; Extra Trees `t038_08d814e7` at 0.35, with neither. Both have builtin origin, so direct LLM weight is zero while ancestry and actual code-bearing weight are 0.65.

All refits use 8,694 training rows and zero validation rows. On text reached its prescribed 56 iterations; metadata says `converged:false`, so no optimizer-convergence claim is made, although the fixed iteration capacity completed and no cooperative deadline fired. Extra Trees completed 400/400 trees. Both plans have empty budget-excluded and incomplete lists. The on guard rejected the first partial-member publication, then published the completed two-member selection. There is no missing third model or refit truncation.

The single/ensemble selection weights and ancestry are facts about implementation and saved primary selection. They do not estimate the causal value of a feature, the toolkit or a research action, and this audit makes no comparison of external quality.

## Files and limitations

`toolkit_behavior.json/.md` contain the schema-3 audit; `case_summary.json` adds worker flags, text fit metadata, exact code-delivery checks, explicit engine rejection versus delivered rejection context, full refit plans and hashes. `collect_inner_details.py` is a JSON-only supplementary extractor. All inspection and diagnostics here were already saved by the immutable run; no new training, API call, source edit, outer inspection or rerun was performed.
