# Staged atomic generated-code removal

Promotion update, 2026-10-22 02:17 UTC: both independently reviewed interface patches are now integrated in production `src/`; full-suite and release verification are pending. See [integration receipt](../v19_rev1_release/integration.json). The frozen original v19 archive and interrupted suite remain unchanged. The following staging record describes the earlier review state.

This is an isolated interface correction for the reserved future `v19_rev1` release. It is **not merged, packaged or deployed**. Root `src/`, frozen v19 ZIP, current benchmark runs, runners, plans and dependencies are unchanged. No predictive-quality conclusion is drawn.

The observed failure was a mismatch between visible recipes and executable storage: the LLM sees `feature_code_sha256`, while a successful parent can store actual `feature_code` without that key. Deleting only the visible hash therefore left the source active, producing a semantic duplicate instead of the requested ablation. `synthetic_reproduction.json` reproduces that generic behavior against the unchanged baseline, then verifies its removal in the staged helper.

The supported removal proposal is:

```json
{
  "parent_id": "successful_observed_trial",
  "overrides": {"feature_code_sha256": {"$delete": true}},
  "hypothesis": "Test the unchanged recipe without its generated program",
  "evidence_claims": []
}
```

The real proposal must supply valid observed evidence claims when required by the caller. `overrides.feature_code={"$delete":true}` is an equivalent spelling; both may be supplied together. Either form atomically removes executable source, its hash and inherited stale `feature_request`, including the legacy nested request. It does not change any other model parameters or feature settings, and does not mutate the recorded parent or the proposal object.

Deletion is rejected when no source/reference exists, rather than silently doing nothing. The marker requires Boolean `true`, not numeric `1`. Combining code deletion with an explicit new request, replacement source or code reference is rejected as ambiguous. A new nonempty request **without** code deletion follows the existing coder path and retains its explicit intent. Explicit null/deletion of an inherited request is compatible with removing code. Arbitrary inline source replacement inside overrides remains forbidden. Full candidate handling is unchanged.

Other structured settings are intentionally preserved. If they explicitly reference columns that disappeared with the removed program, normal column validation must reject those references; this patch does not guess replacement columns or silently remove another feature operation. Likewise, deleting an already-tested program can legitimately match some *other* previously evaluated recipe; existing graph duplicate rejection still applies. The fix prevents the deleted program itself from being resurrected.

Changed files in `.local_setup/v19_revision_candidate/src/`:

- `frankenml_context.py`: strict deletion marker, atomic code/reference/request cleanup, ambiguity and no-op checks.
- `frankenml_llm.py`: supported syntax in planner policy/output contract; complete-candidate versus parent-override inheritance clarified.
- `frankenml_llm_vocabulary.py`: same executable contract and removal example.

`v19_rev1_atomic_code_removal.patch` contains these source changes and the new `test_code_removal_interface_v19_rev1.py`. The staging directory has a copy of current source plus only the focused tests. Baseline source hashes, staged hashes and patch hash are in `baseline_source_hashes.json` and `review.json`; the copied test and log are retained alongside them. Apply/promotion remains a separate future action after the current frozen comparison.

Verification: **40 focused tests passed in 0.729 seconds**, pinned to one CPU with BLAS/OpenMP thread limits of one. Nine new methods include 48 seeded property combinations across three model families and both deletion spellings; source-only/source+hash/hash-only parents; parent/proposal immutability; unchanged unrelated settings; effective fingerprint change; strict malformed-marker/no-op/ambiguity rejection; replacement-request preservation; actual Planner→Graph acceptance without coder access; and Engine primary/full frame selection followed by trusted worker transport to a mocked estimator boundary with no generated code. Existing context, feedback and vocabulary checks also passed. The worker contract test mocks process isolation and stops at the estimator boundary: it is not a live sandbox or model-quality test. No model fit, API call, CSV/NPZ/model read, prediction artifact or evaluator access occurred. The full test suite is deferred until the current benchmark series finishes.

An independent read-only reviewer repeated the 40 tests and added ten ordinary-override equivalence probes plus four mocked Planner combinations covering toolkit on/off and source-only/source+hash parents. All passed, with no blocker found; see `INDEPENDENT_REVIEW.md`. This does not replace the deferred full suite or establish predictive quality.

Reproduce the focused checks:

```bash
taskset -c 0 env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 \
  .venv/bin/python -m unittest discover -s .local_setup/v19_revision_candidate/tests -v
```
