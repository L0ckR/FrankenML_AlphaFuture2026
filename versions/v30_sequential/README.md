# V30: whole-ensemble admission and bounded LLM waiting

This is an isolated candidate derived from V29. It does not modify or resume the
running V22/V28/V29 comparison. It retains the sequential controller, TabM,
OOF tools, organizer requirements and a flat Python-only submission.

## Ensemble admission

A component's poor individual score, failed standalone quality confirmation or
negative feature-ablation gain no longer vetoes an experiment with that component.
The blend or stack is evaluated as one frozen recipe, including its members,
weights and postprocessing. Its own paired admission, temporal reconstruction
where applicable, final confirmation and comparison with the current champion
still apply. Reusing a weak component does not make it independently publishable.

Execution validity, data leakage, generated-code isolation, exact code/recipe
provenance, common validation rows and finite aligned predictions remain hard
requirements. Missing or cyclic ancestry and unsafe generated features are
rejected. Existing OOF/temporal restrictions are preserved. Full refit keeps the
selected atomic composition; failure cannot silently publish a partial ensemble.

The LLM prompt now describes this distinction. Tests cover complementary weak
components that improve the whole, harmful ensembles, valid generated features
with negative standalone ablation, temporal validation, and preservation of a
stronger current champion.

## MiMo waiting policy

The first 12 observed V29 classification requests contained six parsed successes,
five timeouts and one invalid-JSON response. The failed requests consumed about
900 seconds. Successful responses in that sample took up to 113.5 seconds;
another version had a successful 168.9-second call. These observations motivated
an operational time bound, not a claim that every slow response is useless or
that the server-side cause is known. The frozen run was not changed.

V30 uses these bounds, always below the caller's remaining allowance and the
engine's training/refit reservations:

- One HTTP exchange: at most 120 seconds, covering connection and complete body
  consumption. SDK automatic retries remain disabled.
- Planner/repair role, including JSON correction: at most 150 seconds total.
  Feature roles and final review: at most 120 seconds total.
- Failed or cancelled HTTP work: 180 seconds initial credit, recovering by
  0.10 seconds per elapsed second. Successful work does not consume this credit.
  Excluding the separate final-review allowance, failed HTTP wall time is bounded
  by `180 + 0.10 * elapsed_seconds`, apart from cancellation/OS overrun retained
  as debt. This is a time budget, not a fixed number of LLM calls.
- When credit is exhausted, the owner continues model search; it does not sleep.
  Recovery waits for enough credit for a full 120-second probe. A shorter caller
  deadline is never extended. One full initial timeout can cause about ten
  minutes of cooldown; this conservative tradeoff needs live comparison.
- Review has an independent wall allowance and retains the engine's existing
  token/time reservation. Transient failures do not permanently disable planning.
- Known MiMo routes use `max_completion_tokens=8192`, including reasoning, with
  no model switch or reasoning-mode change. Unknown gateways keep their previous
  request contract. Live acceptance by the gateway has not been tested here.
- Context packing has a working target of 64,000 characters for planning and
  smaller role-specific targets. This is distinct from the unchanged hard
  65,536-token context window. Packing preserves column identities, required
  recipes/code and the delivered fact catalogue; mandatory content may exceed
  the working target while still subject to the hard token check.

New diagnostics record the actual request and role deadlines, failed-wall
credit, cancellation, completion cap, reasoning-token counts when provided,
truncation and retry eligibility. Incomplete responses are not executable.
Non-streaming transport cannot diagnose time to first byte or attribute a
timeout to queueing, network or server inference; unknown causes stay unknown.

The capability decision follows the official [MiMo API documentation](https://mimo.mi.com/docs/api/text-generation/openai-api),
the [OpenCode Go model route](https://github.com/anomalyco/models.dev/blob/dev/providers/opencode-go/models/mimo-v2.6-flash.toml),
and [OpenCode's Chat protocol](https://github.com/anomalyco/opencode/blob/dev/packages/ai/src/protocols/openai-chat.ts).
These sources informed the request format; they are not live compatibility or
latency evidence.

## Validation and release

`validation/contract_tests.json` and `validation/contracts_final.log` contain the
aggregate local regression tests. New timeout tests use an injected clock and
mock transport; they cover recovery of a healthy 100-second response, shared
correction deadlines, cancellation accounting and reserved final review.
`validation/offline_package_imports_001/verification.json` checks the exact ZIP's
imports, defaults and dependencies under a kernel network prohibition. It does
not run the full submission entrypoint or measure prediction quality.

`validation/protected_after.json` verifies the 108 protected files captured
before this work. `release.json` records the source and artifact hashes. The
default budget remains 10,620 seconds (2 h 57 min), 8 CPU and 32 GiB RAM.

No live LLM request, installation, download during fitting or quality benchmark
was performed for V30. There is no demonstrated V30 score gain yet, and provider
timeouts are bounded and recoverable rather than claimed to be eliminated.
