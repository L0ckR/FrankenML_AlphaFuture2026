# Independent review: staged atomic generated-code removal

Verdict: **no blocking defect found in the reviewed interface scope**. The staged change fixes the reproduced visible-hash versus executable-source ambiguity. It remains unmerged and unmeasured for predictive quality; the frozen v19 comparison is not evidence for this corrected version.

Reviewed artifacts: README.md, review.json, synthetic_reproduction.json, v19_rev1_atomic_code_removal.patch, the three changed files in `.local_setup/v19_revision_candidate/src/`, and the new focused tests. `git apply --check` passes against the current baseline. All 34 baseline source hashes match baseline_source_hashes.json. Staged source, test and patch hashes match review.json.

The resolver removes inline feature_code, feature_code_sha256 and inherited feature_request as one unit when either documented code deletion spelling is used. It also clears the legacy nested request, preventing regeneration of the removed program. Raw source-only parents, source-plus-hash parents and hash-only records are covered. Resolution deep-copies the parent; nested feature settings and the submitted proposal remain unchanged. Unrelated model settings, transformations, selected columns and interactions survive unless explicitly overridden.

Ambiguity handling is explicit: code removal combined with a replacement source/reference or a new request is rejected; null or explicit deletion of a stale request is accepted. Only the exact Boolean-true deletion marker is valid. Deleting absent code is rejected. New requests without a deletion marker keep their existing coder path. Ordinary valid non-code overrides remain equivalent to the baseline; complete-candidate handling is untouched.

The supported example and planner policy agree with execution, including the distinction between complete candidates and parent-plus-overrides inheritance. Both toolkit flags support removal. In mocked real Planner calls under FRANKEN_LLM_TOOLKIT=0 and =1, removal succeeds without invoking the coder even when generated features are disabled, preserves unrelated recipe settings and changes the effective semantic fingerprint. The existing focused tests additionally exercise Graph acceptance followed by intentional duplicate rejection, Engine primary/full frame selection and trusted worker transport up to a mocked estimator boundary. These checks do not run an actual estimator or sandbox.

Independent verification, pinned to CPU 0 with OpenMP/BLAS thread limits of one:

- Re-ran the 40 staged tests: **40 passed**, unittest runtime 1.137 seconds. This includes the seeded removal matrix, no rehydration, immutable parents/proposals, conflicting requests and effective configuration checks.
- Added an ephemeral read-only assertion run: **10** ordinary-override baseline equivalence cases and **4** actual mocked Planner cases covering both toolkit flags and source-only/source-plus-hash storage passed.
- Verified all declared baseline/staged hashes and patch applicability. No root source, ZIP, runner or protocol changed. No API call, model fit, real dataset, prediction artifact or evaluator access occurred.

Limits are appropriate and already documented: removing code may legitimately duplicate another previously tested no-code recipe; explicit structured features referring to removed columns must still fail normal column validation; the patch does not silently rewrite those other settings. Full-suite validation, packaging and any measurement of model quality belong to a separate later release. There is no reason to broaden this patch into search or model-selection changes.

Reviewed SHA256 identities:

| Artifact | SHA256 |
|---|---|
| Staged frankenml_context.py | `600c159dc39b64ec3c8f0275496a5884a4fa5f799dcaecaaa21bfbc145f3260f` |
| Staged frankenml_llm.py | `f03b51d96e02533a73f3da30d44f39d8e3e20d708374a348a1d9c4ce946652bb` |
| Staged frankenml_llm_vocabulary.py | `69213b7199aabcff2cf34c8f33ca2eeb2a6f71f57d2e04698baddb14dd88bfb9` |
| Focused test file | `1a175da095a117c4a3953c96c5db06c2863fa0e5f6b56e081272912a30aa5f08` |
| Staged patch | `c39caacff2f30ddca542725c7b014bc787366417efaa2e2f0a5f8575a77b0b1f` |
