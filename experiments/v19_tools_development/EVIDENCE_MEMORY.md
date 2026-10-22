# Durable evidence memory and exact code inspection (v19 candidate)

This implementation is staged. Production `src/`, frozen archives, benchmark inputs and active frozen runs are unchanged. It introduces no dependency outside the existing requirements; the memory module itself uses only the Python standard library.

## APIs and integration

`research_memory_archive(history, research_results)` produces a deterministic comparison ledger. Canonical JSON uses sorted keys, UTF-8, compact separators and finite JSON numbers. The archive includes the hashes of **every** supplied primary record/result, separate secondary comparisons and their folds, literal acceptance prose, explicitly structured acceptance criteria, and structural code ancestry. It does not merge a later positive comparison with a different baseline into an earlier negative/mixed comparison. It is complete for comparison evidence; original full raw trials/results remain the source for fields not copied into the ledger.

`research_memory(history, research_results, parent_ids=(), limit=4000)` builds a bounded delivery view. It protects the latest direct LLM experiment's parent ID, parent/child scores, and measured same-split utility delta even when that experiment is outside the recent/top-parent window. A failed or different-split experiment has no invented quality delta. Adverse rows include any negative fold and any explicitly failed acceptance rule. Relevant parents are prioritized. At least one adverse comparison retains an exact numerical summary even at the minimum budget; `summary_only` and `fold_details_in_archive` distinguish that summary from full fold evidence. Other omitted adverse rows remain counted and hashed. `all_adverse_comparisons_visible` is true only if none were omitted. A minimum budget of 1,600 characters is required.

The candidate planner persists `research_memory_<canonical SHA>.json` in the run directory. New files use atomic replacement; an existing file is verified against exact canonical content. A corrupt/unreadable archive produces `archive_persisted: false` and a logged persistence failure. A bare call to the standalone module performs **no file I/O**; its caller must persist the archive. The payload carries the archive name/hash and persistence state.

The planner receives all history/research results from Engine. It displays bounded recent tool results plus durable memory, rather than appending all raw history. The last LLM comparison and delivered adverse means/minima have protected citation facts. A narrow fallback is recomputed from all raw sources when the entire request is under pressure, preserving accurate omission hashes. The final-review role and requirements are included in the actual wire budget.

`inspect_generated_code(record, start_line=1, max_lines=40, chars=1600, *, start_column=0)` reads only exact `candidate.feature_code` bytes stored in the supplied record. It returns source/page SHA-256, full line/character counts, start/end offsets, exact page text, continuation coordinates and explicit truncation. Source SHA hashes UTF-8 bytes; offsets count Unicode characters. A stored hash without source returns unavailable, with no reconstruction or path lookup. `start_column` is necessary to continue through a long single line; it is zero-based, while `start_line` is one-based. `chars` limits code text, not the metadata envelope. The helper caps a page at 200 lines and 16,000 text characters.

`compact_code_inspection(page, maximum=1500)` preserves exact page prefixes under delivery pressure and recalculates page hashes, offsets and continuation. It never presents a prefix as complete source. Recorded feature counts/deltas remain metadata and do not establish causal quality. `inspect_trial.generated_code` survives the tool compactor, with exact or explicitly omitted recipe state and numeric diagnoses. Column inspection retains its representation stage (`raw`, generated, or fitted), `fitted_on` scope and training flags. Full transformer metadata is linked by hash when compacted.

## Toolkit comparison flag

`FRANKEN_LLM_TOOLKIT=1` is the default. Setting it to `0` disables v19 memory persistence/delivery, new tool schemas and code-inspection prompts, new inspection delivery fields, and active fitted-transform proposals in the LLM sanitizer. The original LLM, `inspect_trial` and `validate_recipe_pair` remain available. Configuration logs and Planner summary expose `toolkit_enabled`. Engine, skill and vocabulary gates are owned by the integrating team. Both flag values are checked on the actual mocked SDK wire.

## Explicit acceptance rules

Only an explicit `acceptance_criterion` object is interpreted:

```json
{"minimum_utility_gain": 0.0, "require_all_folds": true}
```

Gain must be **strictly greater** than the threshold. `true` requires every complete paired fold; `false` requires the mean of all complete paired folds. Missing, failed, duplicate-ID or nonfinite fold evidence yields `insufficient_evidence`. A budget stop before any planned fold, or a declared plan count that is invalid or differs from completed paired folds, also yields `insufficient_evidence`. Historical results without a declared plan retain the complete-observed-fold semantics; current Engine actions record the plan. An invalid criterion is reported as invalid. Literal freeform reason is preserved and hashed, never parsed as a numerical rule.

For generated-code ablation, `baseline_record_id` identifies the synthesized locked no-code recipe, `baseline_source_kind` distinguishes it from a primary trial, and candidate/baseline record hashes remain in the archive. Ancestry and matched secondary ablation are development evidence, not independent causal proof or a hidden-test estimate.

## Verification

Tests run without live API calls or model training:

- `test_evidence_memory_v19.py` and `test_evidence_wire_v19.py`: **23 tests passed**. Includes real Planner → mocked SDK wire payloads at 8,000/18,000 characters, late negative LLM parent deltas, negative/mixed outcomes followed by positive different-baseline outcomes, deterministic archive identity, corrupt archive handling, combined failure/code/history pressure, exact CRLF/Unicode pagination, synthesized ablation provenance and fitted-config rejection before execution.
- Existing `test_*context*.py`: **28 tests passed** after integration.
- A combined failure + generated-code inspection + 20 mixed comparisons exposed context pressure. The final mocked provider-wire review is 7,937 characters at the 8,000-character limit, retaining execution/tool status facts and one adverse numerical summary; 19 other comparisons and the visible summary’s detailed folds are explicitly linked to the archive. Required review IDs without any available citation fact yield `rejected_evidence`, not accepted coverage.

Commands from the repository root:

```bash
.venv/bin/python -m unittest discover -s .local_setup/v19_candidate/tests -p 'test_evidence*19.py'
.venv/bin/python -m unittest discover -s .local_setup/v19_candidate/tests -p 'test_*context*.py'
.venv/bin/python experiments/v19_tools_development/replay_evidence_memory.py
```

The read-only replay uses only completed rev3 classification `trials.json` and `research_results.json`; it reads no outer labels, evaluator arrays or predictions. Its source hashes and output details are in `evidence_memory_replay/summary.json`. The old last direct LLM experiment `t016_c62b2e1c` retains its parent utility delta **−0.007983479277511973** at every tested memory limit. Both mixed secondary results remain in the archive. At a 1,600-character memory budget, one adverse numerical summary is visible with detailed folds explicitly omitted and the other comparison explicitly omitted; at 4,000/8,000/18,000, both are visible. The older result producer did not save acceptance prose/criteria, so replay correctly reports these unavailable. This replay demonstrates context preservation, **not a new model-quality result**.

The request-evidence audit summary uses schema version 4 and copies the exact delivered compact inspection, code-page, representation, acceptance and virtual-baseline fragments, plus delivered adverse comparison summaries. These are audit fields, not additions to provider context.

## Files and remaining limits

Standalone source: `staged_source/frankenml_evidence_memory.py`. Candidate integration: `.local_setup/v19_candidate/src/frankenml_evidence_memory.py`, `frankenml_context.py`, `frankenml_llm.py`; candidate tests are under the same tree. Root owns Engine, action validation, research-fact collection and final promotion.

A bounded request cannot display unbounded evidence. Hashes establish linkage/integrity, not that omitted evidence was read. Filesystem durability depends on the archive write succeeding. Structured rules evaluate numerical comparisons only; freeform theory, acceptance-policy changes and causal claims still require judgment. Stored feature-code counts are not an estimate of that code's independent contribution. No Kaggle grandmaster, SOTA or external-score claim is supported by these tests.
