PREPARED, NOT EXECUTED. No paid API calls or model fits.

Run only in the testing system, after it injects OPENROUTER_API_KEY.
Choose one actual capable OpenRouter endpoint slug. Do not put a key in argv or files.

From this copied research directory:
python3 -B scripts/compare_reasoning.py run \
  --manifest bounded_comparison_001/manifest.json \
  --provider 'EXACT_ENDPOINT_SLUG' \
  --api-key-env OPENROUTER_API_KEY \
  --output results_low_medium_001 \
  --execute-paid-calls

6 fixed actual contexts x reasoning low/medium; alternating order; maximum12 calls; no retries/followup fits.
model=qwen/qwen3.8-27b; reasoning.enabled=true; reasoning.exclude=true; JSON object; max_tokens8192; absolute120s/call.
Fixed provider only/order, allow_fallbacks=false, require_parameters=true.
Exact rev8 Planner/parser with separately crosschecked final rev9 native transport. No hidden reasoning/headers/key saved.
Exclusive one-run claim forbids resume/duplicate execution. Fatal authentication/configuration errors stop remaining cells.
Winner requires all6 arm cells accepted, actualprovider consistency across12 and exactmodel, valid reasoning-token telemetry.
Compare total wall including validation/failures; no quality or RMSE/F1 claim.

Full details and limitations: README.md
Manifest SHA256: 0a5da42a488f29c191aefbc0fcabd321815cf0e0fdee5f883608b6cab156dfdf
