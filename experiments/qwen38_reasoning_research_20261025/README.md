# Bounded Qwen3.8 reasoning comparison — prepared, not executed

This package prepares **six saved actual planner contexts × low/medium = at most 12 calls** to `qwen/qwen3.8-27b`. No paid call, key lookup, training, tool execution or holdout evaluation was performed during preparation. Credentials are expected only in the testing system.

The fixed cases cover initial classification, the winsorize/defaults context from the stopped classification run, the earlier invalid temporal-lag context, long measured regression history, a classification tool context, and temporal regression. They contain saved internal metadata, recipes and measured feedback. Original data and prediction files were not opened.

`bounded_comparison_001/manifest.json` pins the helper, all 57 files of the exact rev8 production package, every case snapshot, frozen system/user messages, and the alternating call order. The local production generator is rebuilt and checked against all frozen messages before any paid call. The same messages are used in both arms.

The transport sends:

```json
{
  "model": "qwen/qwen3.8-27b",
  "max_tokens": 8192,
  "response_format": {"type": "json_object"},
  "reasoning": {"enabled": true, "effort": "low OR medium", "exclude": true},
  "provider": {
    "order": ["EXACT_ENDPOINT_SLUG"],
    "only": ["EXACT_ENDPOINT_SLUG"],
    "allow_fallbacks": false,
    "require_parameters": true
  }
}
```

Sampling overrides are absent, as in the production request; both arms use the same fixed endpoint. There are no SDK/HTTP retries or JSON repair calls. Each call has a 120-second absolute timeout. At most 1,440 seconds are spent awaiting the 12 calls, plus bounded local preparation and validation. A returned coder request is recorded without an additional call. Research actions are admitted but not executed.

## Run only in the testing system

Copy this research directory, including `bounded_comparison_001/production_source`, to the testing environment. Use the existing project Python environment with `httpx` and the production package's normal dependencies. Let the testing system inject `OPENROUTER_API_KEY`; do not put the key in a command, file or report. Select **one exact capable endpoint slug** from current OpenRouter endpoint metadata and keep it fixed.

From the copied research directory:

```bash
python3 -B scripts/compare_reasoning.py run \
  --manifest bounded_comparison_001/manifest.json \
  --provider 'EXACT_ENDPOINT_SLUG' \
  --api-key-env OPENROUTER_API_KEY \
  --output results_low_medium_001 \
  --execute-paid-calls
```

The placeholder must be replaced with an actual endpoint slug. No specific provider is silently selected. The helper creates an exclusive `run_once_claim.json` beside the manifest before the first paid call. It cannot resume or run again with another output directory. An interruption leaves its original started/receipt files for investigation; it does not justify retrying an uncertain request.

HTTP 400/401/402/403/404/422 stops remaining calls with a partial summary. Ordinary timeouts and malformed model JSON are recorded once; the predefined remaining cells continue. No failure is converted into success. The original manifest and source files stay unchanged.

## What the comparison measures

The exact rev8 production Planner performs envelope parsing, parent inheritance, feature normalization, citations, semantic admission and provenance receipt creation. Additional checks reject already measured or pending duplicate recipes. This package does not loosen those checks or call model fits.

The new rev9 provider implementation was compared offline: its low/medium body is identical after adding only the fixed `provider.only/order/allow_fallbacks` routing fields above. Rev9's planner/parser/recipe semantics match rev8; its changes are provider transport and transport metadata. This remains a **rev8 Planner plus a separately checked research transport**, not a falsely relabelled exact-rev9 run. Source evidence is in `validation/offline_contract_001/rev9_source_crosscheck.json`.

Receipts retain visible model JSON, accepted recipes/actions or rejections, request hashes, total and transport elapsed time, finish reason, actual reported model/provider, numeric usage/reasoning/cache tokens and reported cost. `visible_tokens_derived` is completion tokens minus reasoning tokens only when the arithmetic is valid. First-token timing is unavailable in this non-streaming comparison. Raw response envelopes, headers and hidden reasoning text are never saved; the key is redacted from every retained string.

An arm is eligible only if all six contexts pass, reasoning and visible-token telemetry are valid, the returned model is exactly the requested identifier, and the actual provider is consistent across all 12 responses. No unverified model aliases are accepted. Missing telemetry or routing evidence prevents a winner. Among eligible arms the helper selects the lower **total wall time including local validation and failed cells**, not the lowest transport median. Every failure remains in the results.

Six pairs are a small interface/latency diagnostic. Cache usage and order effects are recorded, not assumed absent. Admission of a tool request is not proof that executing it improves RMSE/F1. This comparison does not measure downstream model quality, guarantee target metrics, or automatically change the production policy.

## Offline verification

`scripts/test_compare_reasoning.py` covers the exact saved positive response, fabricated citations, the captured temporal-lag failure, unchanged message identity, actual rev9 wire compatibility, secret/hidden-reasoning exclusion, routing/model and token-accounting requirements, total-time selection, 12 single-attempt timeout receipts, one-call fatal-auth stop, and duplicate-run rejection. The test calls use mocked local transports; there are no paid requests or fits.

The pre-call manifest is already prepared. Do not regenerate it after seeing benchmark responses. If a later implementation or experiment is needed, preserve this package and create a separately reviewed protocol.
