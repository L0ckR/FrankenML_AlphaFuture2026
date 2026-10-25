# V29: sequential candidate with optional TabM

This is an implementation candidate, not a measured replacement for the best
submission. No new hourly live-LLM benchmark or Boosters score is claimed.
The V28 sources, archive and registered experiment protocols remain unchanged.

## Architecture changes

- Primary fits and research remain sequential. Planner requests are batched;
  a new primary fit is no longer mistaken for new tool feedback. Measured API
  latency determines how many completed fits precede another planner request.
- Secondary ML checks run independently of API availability. Every non-anchor
  candidate, including builtin mutations, faces the same canonical comparison
  against the fixed initial anchor. Generated feature code also needs ablation.
  Historical failures on a different baseline or split cannot veto a recipe.
- Automatic admission checks reserve measured fit time, including ablation,
  instead of an impossible small-run percentage ceiling. Time for final review,
  confirmation and refit is reserved separately.
- Children use explicit `parent_id` plus `overrides`. Standalone candidates need
  complete recipe fields. Omitted child parameters cannot reset parent settings.
- Retry state distinguishes transient transport, malformed responses and
  permanent configuration errors. Default API usage is bounded by the run
  deadline; explicit user call/token limits still apply. A transport timeout
  does not consume the same-evidence semantic retry allowance.
- Training-only feature profiles collapse demonstrated no-op configurations.
  Constant generated columns are removed using the fitted training schema.
  Unknown generated-code representations are never normalized as raw inputs.
- Linear solver convergence and fixed-epoch neural refit completion are checked
  before atomic publication. Incomplete replacements keep the previous artifact.

These changes address observed control-flow and selection failures. They do not
establish a quality improvement, and the system still restricts generated code
to isolated feature programs rather than providing an unrestricted shell agent.
Retrieval of archived negative evidence has not been redesigned in this release.

## TabM tool

LLM recipes can select `family="tabm"`, change its architecture/training and
preprocessing settings, and use successful TabM trials in fixed blends or OOF
ensembles. It is optional and is not inserted into the initial default portfolio.
The same admission, temporal/group split and confirmation rules apply.

The implementation uses the official neural core from
[yandex-research/tabm](https://github.com/yandex-research/tabm/tree/28e47ae301c92ec37787dde1ce923a0793f405b4),
commit `28e47ae301c92ec37787dde1ce923a0793f405b4`.
The full Apache-2.0 license and modification notice are embedded in
`src/frankenml_tabm_vendor.py`. This is basic CPU TabM without numerical embedding
modules. It uses the organizer's existing `torch==2.5.1`; it never installs
packages, downloads model weights or accesses the network while fitting.

Preprocessing learns numeric imputation/scaling or quantiles and bounded category
vocabularies on training rows only. Losses train each ensemble head independently;
classification averages probabilities across heads. Early stopping uses the
requested metric on the original target scale. OOF/base and final refits use
fixed epochs without receiving validation labels. Missing optional dependencies
produce an explicit failed trial, not a silent replacement learner.

Long text remains the job of `text_linear`; TabM treats string columns as bounded
categories and does not provide language embeddings. CPU cost and memory remain
subject to worker limits.

## Evidence that motivated the optional tool

The separate frozen manual study used provided training data, previously exposed
development partitions, one seed, and its own confirmation split. These are not
the external hourly comparison metrics and cannot be converted to Boosters points.

| Study confirmation | Non-neural reference | TabM | Fixed 50/50 blend |
| --- | ---: | ---: | ---: |
| Regression RMSE, lower better | 34.535641 | 33.096960 | 33.033830 |
| Classification Macro F1, higher better | 0.640562 | 0.583650 | not tested |

Regression benefited, classification did not. Learned feature imputation had
mixed development-window results and is not made a new default. Existing
training-label ambiguity diagnostics are reused. No dataset names, IDs or class
names are hardcoded into model selection.

## Source attribution and validation

Transient backoff logic is adapted from OpenAI Python SDK v1.68.2; the source URL,
modifications and complete Apache-2.0 license are in `frankenml_llm_recovery.py`.
No SDK dependency was added. See
[TabM paper](https://arxiv.org/abs/2410.24210) for the underlying model design.

`scripts/test_contracts.py` runs the current contracts, including meaningful
retained ML tests. Historical tests encoding superseded origin exemptions and
global rejection semantics are not asserted as current behavior.
`scripts/verify_submission.py` imports the exact extracted archive, checks default
resources, deliberately breaks native thread control, and executes two synthetic
tasks with network denied by the kernel. TabM's real worker checks are separate.
Test summaries, archive provenance and frozen-file verification are recorded in
`validation/` and `release.json`. Test API responses are fixtures; no live provider
or leaderboard evaluation is implied by functional success.

Build: `python3 versions/v29_sequential/scripts/build_submission.py --output submissions/frankenml_solution_v29_sequential_tabm_candidate_flat.zip`

Only flat `.py` files enter the archive. Dependencies and licenses are not fetched
at runtime; license text lives inside the vendored Python modules.
