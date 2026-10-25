# V30 rev1: TabM scheduling repair

This revision supersedes the V30 candidate that inherited `KeyError: 'tabm'`
from V29. The only production module changed relative to V30 is
`src/frankenml_search.py`. The frozen comparison, its archives, data, runtime,
receipts and selection rules are unchanged.

The search planner previously accepted TabM proposals but lacked a cold-start
cost for their first fit. It now has an explicit scheduling prior for every
supported ordinary family, including TabM. The initial TabM estimate is 120
seconds; this is not a fit timeout or an experiment-count limit. Measured fit
times replace it, including in ensemble cost estimates. Invalid timing metadata
cannot create an infinite/undefined cost or break parent ranking. Unknown
families remain explicitly rejected. Existing mutations and quality gates are
unchanged.

The whole-ensemble admission and LLM waiting policy introduced in V30 are
retained. Default execution remains sequential, 2 h 57 min, 8 CPU, 32 GiB RAM,
with a 65,536-token context limit. No dependency or model download was added.
The ZIP contains only 54 top-level Python files, including the existing vendored
TabM implementation and its license.

## Evidence

- `validation/contract_tests.json`: the aggregate regression suite, including
  first LLM-origin TabM queue selection for both supervised task types,
  insufficient-budget behavior, all-family scheduling coverage, measured costs,
  ensembles, mutations, actual small TabM fits and serialization.
- `validation/offline_package_full_001/verification.json`: tests the exact ZIP
  under a kernel network prohibition. This includes imports/defaults, forced
  native thread-controller failures, and ordinary regression/classification
  entrypoint runs through full refit and final CSV verification.
- `validation/tabm_lifecycle_003/verification.json`: exercises controlled LLM
  response parsing/admission, the real sequential queue, real TabM training,
  secondary validation, final selection, refit and submission. This is a
  manually stepped synthetic Engine lifecycle with three predeclared linear
  baseline recipes. Both regression and classification passed. The provider
  transport is a declared test fixture; it is not a fresh live MiMo request.
  Natural quality selection and any explicit final-publication branch coverage
  are reported separately. A forced test branch is never evidence of a quality
  gain or an autonomous LLM choice.
- `validation/lifecycle_verifier_contracts_003.json`: five lightweight contracts
  for the verifier, real response parsing, clean environment, archive validation
  and kernel network denial.
- `validation/tabm_engine_run_001/verification.json`: the complete unmodified
  `Engine.run()` loop on a synthetic regression task, with the same declared
  three-recipe baseline portfolio and an explicit four-trial test budget. Only
  the provider transport is a fixture. The controller itself plans, enqueues,
  trains TabM, validates it, reviews results and publishes the final selection.
  No quality gate is overridden in this check.
- `validation/protected_after.json`: hashes of 164 protected files, including
  the frozen comparison and the previously published V30 sources/archive.
- `release.json`: exact ZIP/source hashes and verification receipts.

These checks establish functional behavior on synthetic tasks. They do not
establish higher competition scores, universal TabM superiority, or acceptance
of the new V30 request settings by the live provider. V29's existing failed
attempt remains failed; it is neither repaired nor rerun by this work.

Two earlier lifecycle receipts remain as failures: the first fixture incorrectly
represented a new model family as a child parameter mutation, and the second
verifier tried to read a temporary worker input that production deliberately
deletes. Both verifier errors were corrected without changing the release ZIP.
