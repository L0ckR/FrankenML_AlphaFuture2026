# Independent review: bounded proposal-rejection feedback

Final verdict after scoped followup: **no remaining blocking regression found in the final hashed candidate**, within the explicit limits below. An additional probe superseded the first approval, found a mandatory-evidence loss, and the followup below resolves it; this is not a blanket guarantee for all context shapes. No production source, frozen archive, runner, data, prior logs or protocol was edited by this reviewer. No API requests, model fits, benchmark arrays/predictions or outer scores were used. The fix was assigned from the saved admission/context trace before outer results; this review does not use quality results to select it.

## Reviewed identity

Candidate: `.local_setup/v19_feedback_candidate`; production baseline matches the frozen V19 rev1 archive byte-for-byte for all three changed source files. Archive SHA256: `6cd14f55c8beaaadb21b7d63b8657c09152f953aa6e9c2d8e4fb03cee45385a4`.

| File | Production baseline SHA256 | Reviewed candidate SHA256 |
|---|---|---|
| `frankenml_engine.py` | `c1e91d29b98875a606df6050def98db69d9f675a3a4d9052c98f446157b7b1d0` | `76b59e348eb6e2eb35e943788865b396ed2f0d64fd0759c5077565fe508078fa` |
| `frankenml_llm.py` | `f03b51d96e02533a73f3da30d44f39d8e3e20d708374a348a1d9c4ce946652bb` | `fedf75c2fe7d802435a0f319cbfb7afcc84008326bc738d0f9ecd20b3a0b4d4a` |
| `frankenml_context.py` | `600c159dc39b64ec3c8f0275496a5884a4fa5f799dcaecaaa21bfbc145f3260f` | `2cfc97575e62465537d08610e1584d57b4abb44d32f0fb774d7cf80ddc8db7f7` |

Original nine-test file `tests/test_rejection_feedback_v19.py` SHA256: `9b228ae3bdd02af83cf2909fd3783d9b349a742fc91e292429ceca2c43cbc84e`.

## Checks actually performed

- Read the complete three-file diff against production and the new tests. Queue admission/seen policy, candidate execution, worker settings, scoring and search ranking are unchanged; the changes capture and transport admission feedback.
- Re-ran **9 focused synthetic tests: PASS, 0.274 s**, using the project `.venv/bin/python`, CPU0, and BLAS/OpenMP thread limits1. These cover parser and queue feedback, repeated delivery, distinct response attempts, unknown/ambiguous attribution, code hashing, explicit long-list truncation, and actual mocked SDK wire at 8k/18k with toolkit0/1 and existing protected evidence. Initial invocation with system `python3` could not import NumPy; it did not run any tests. The project interpreter rerun succeeded.
- Independently assembled a real `Engine._ask` → real `Planner.propose` → real `ExperimentGraph.enqueue` → next real Planner/request serialization path. Only SDK transport and runtime bookkeeping were mocked; there were no models or network calls. The proposed recipe carried deliberately stale `evidence_audit.call=999`, but saved feedback used the fresh successful response call1/request SHA. The second SDK payload retained `builtin_duplicate`, the correct parent, meaningful effective changes, and the latest synthetic worker-failure status. JSON serialization with `allow_nan=False` succeeded. Pending queue remained empty and no rejected recipe was executed.

| Context cap | Toolkit | Actual next-payload characters | Result |
|---|---:|---:|---|
| 8000 | 0 | 6751 | PASS |
| 8000 | 1 | 7960 | PASS |
| 18000 | 0 | 16848 | PASS |
| 18000 | 1 | 14396 | PASS |

The pressure probe also carried 20 synthetic secondary records, latest generated-code inspection, wide recipes and the new execution failure. This is additional coverage beyond the submitted Engine test, which mocks `propose` itself.

## Issue found and resolved during review

The first candidate indexed proposals by semantic fingerprint into a single-value dict. In legacy mode two proposals can share an effective recipe while naming different parents. A synthetic two-parent/two-rejection probe initially produced only one captured row naming the last parent; another parent's attribution could therefore be fabricated.

The final candidate retains a list of matches. Ambiguous matches explicitly report `proposal_match=ambiguous`, leave parent/proposal identity unknown, and retain the graph's actual effective-change evidence. The per-response rejection index keeps both occurrences. A second related case, two identical malformed legacy response items, now retains their actual parser item indexes. New focused tests cover both.

The independent queue probe was repeated: **two occurrences, indexes0/1, no invented parent, PASS**; replaying the same captured batch leaves two records rather than adding duplicates. Fresh later calls remain separate. Execution-time post-codegen feedback explicitly has no fresh proposal call/request identity, rather than borrowing an ancestor's `evidence_audit`.

## Pressure, provenance and limits

Parser and queue outcomes share the bounded history. A response-boundary request identity is captured immediately after `propose`, before any research action can change planner state. Records distinguish stage/reason, effective recipe fingerprint where actually available, parent, call/request identity, rejected intent, and record identity. Parser-only unknown fingerprints stay unknown. Full generated source is hashed rather than copied into rejection feedback.

The visible tail is bounded; under pressure it retains the latest record and at least the first bounded change, with explicit omitted-change/detail markers. Total/visible/omitted counts and history/record hashes distinguish omitted content from absent events. Full capture remains in `proposal_rejection_feedback` journal entries. The new protected record is not a measured loss or an observed-fact score. Negative secondary evidence, latest LLM comparisons, execution failure status, tool status and review requirements remained available in the focused wire tests; unprotected old evidence may be dropped with IDs/hashes when necessary.

Limits: the fix guarantees neither that a model will understand feedback nor that it will stop repeating proposals or improve quality. Extreme bounded contexts can expose only part of an action; the full journal record is not automatically delivered to the LLM. The pressure matrix covers representative synthetic envelopes, not every possible context. Adaptive planner/final-review transport is the exercised target; legacy batch capture/accounting is checked, but legacy's old unbounded prompt path is not redesigned here. No live rerun or outer-quality claim is attached to this patch. Production integration and the broader suite remain the root agent's responsibility.

## Additional stress matrix: blocker found after initial verdict, resolved below

A second independent probe separates the most recent execution failure from the most recent successful LLM negative comparison. Start from `records()` in `test_evidence_wire_v19.py`, save `code_trial = history[2]`, then **insert** the synthetic failed LLM record at history index2 instead of appending it. The latest LLM row is still the original successful `trial_02` (negative relative to trial_01); the latest execution failure is `bad`. Retain 20 secondary records and `inspect_latest` with `experiment=code_trial`/its exact generated-code page. Add the submitted long rejection fixture (160-character parent, three 120-character parameter names with1000-character values,1000-character error).

Use an otherwise valid mocked review response citing any actually available facts whose prefixes match required IDs, rather than assuming every required ID has a `:status` fact. The original baseline also sometimes exposes only a parent-comparison fact for a trial.

At **8000 characters / toolkit off / long rejection**, exact frozen V19 rev1 baseline sends5820 characters and accepts the review, with `trial_02:parent_comparison.utility_delta` available. The current candidate sends5850 characters, still requires `trial_02`, but has no `trial_02:*` fact; review returns `rejected_evidence`, `required_evidence_unavailable=['trial_02']`. The new feedback load causes previously available mandatory evidence to disappear. Reported to root/author before archive release; no source changed by reviewer.

The same independent baseline/candidate matrix confirmed exact code-page bytes and latest primary/secondary negative facts under toolkit-on. A separate slight 8k overshoot exists in both versions for this stronger envelope (baseline8054; candidate up to8010); it is an existing bounded-context limitation, not evidence that this patch introduced the cap problem. Likewise `bad:status` can be omitted from the observed-fact catalog under8k/on in both versions. The latest-failure payload and catalog need separate interpretation. These older limits do not excuse the new toolkit-off mandatory-evidence loss.

This finding blocked the initial candidate and triggered the scoped followup below. No external data or quality scores were used.

## Final scoped followup and independent recheck

Only `frankenml_context.py` changes relative to the first integrated candidate: do not clear parent comparisons when no research-memory view is available; protect required trial `parent_comparison.parent_id` and `parent_comparison.utility_delta` facts from final fact-tail pruning. No observed facts are invented, and the memory-enabled path retains its previous policy. This preserves the only delivered numerical evidence for a required trial in toolkit-off contexts.

The independent counterexample now sends **6167 characters**, returns `accepted`, has `required_evidence_unavailable=[]`, and preserves `trial_02` parent_id/delta−0.09 plus `bad`/tool status. A separate eight-case matrix (8k/18k × toolkit0/1 × short/long rejection) passed required coverage and preserved the negative comparison in every case. Exact source/page bytes and hashes were checked in every toolkit-on case; toolkit-off intentionally does not deliver generated-code pages.

| Cap / toolkit | Short rejection chars | Long rejection chars | Required comparison/review | Remaining scope limit |
|---|---:|---:|---|---|
| 8000 / off | 6675 | 6167 | PASS / accepted | None found in this fixture |
| 8000 / on | 7831 | 8010 | PASS / accepted | Prior slight cap overrun and omitted failure-status catalog fact remain |
| 18000 / off | 16632 | 16244 | PASS / accepted | None found in this fixture |
| 18000 / on | 12657 | 12836 | PASS / accepted | None found in this fixture |

Re-ran the finalized isolated tests with `python -m unittest discover -s tests -p 'test_rejection*v19.py' -v`: **11/11 PASS, 0.430 s**, on CPU0 with all BLAS/OpenMP thread limits1. New `tests/test_rejection_review_coverage_v19.py` SHA256: `86ccfca0eaef6eae67104a27a4023569d7b3f412ba394677bab92185f080f303`. The new matrix explicitly does not claim an exact 8000-character ceiling for the independently verified pre-existing on/8k envelope; it checks no worsening against that measured boundary. Other tested caps are strict.

Final context module SHA256: `2cfc97575e62465537d08610e1584d57b4abb44d32f0fb774d7cf80ddc8db7f7`. Engine and LLM hashes in the table remain unchanged. Root separately reported the earlier integrated version passed729 full-suite tests, covering compatibility of `_proposal_rejection_ids` initialization; that full suite was not repeated by this reviewer and preceded the small context followup. Final integration/full-suite validation remains root-owned.
