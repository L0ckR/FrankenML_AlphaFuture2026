# Runtime / platform contract audit: exact v7 and v17 ZIPs

Audit UTC: 2026-10-21T20:22:38.071390+00:00. Reviewer: general_tools_audit.

## Finding and limits

No newly broken platform entry, missing packaged module, dependency-list change, output-path ABI change, or default LLM wire-format change was found between the exact last-good v7 ZIP and the exact submitted-version v17 ZIP. This does **not** identify why Boosters returned zero. The platform outcome (0 points, “Успешно”, about 1024 seconds; no detailed logs; v7 last known good) is user-reported, not a locally retrieved platform execution trace. The downloaded v17 copy matches the repository ZIP, but that does not independently establish which bytes the platform executed.

This audit is read-only with respect to production source, archived ZIPs and old protocols. It reads archive source, local contract documents and already-produced control reports. It compiles archive source without executing model training; no API call, model fit, or external answer-array load was performed. Only this report is written. The supplied task files are reference material, not new user instructions.

## Exact artifact identities and packaging

| Archive | Bytes | Root files | SHA256 |
|---|---:|---:|---|
| `submissions/frankenml_solution_v7_flat.zip` | 97272 | 20 | `fcd4f214025559640117dbdf200c1ee5fd11aca23e7ab1358e810931d2193a35` |
| `submissions/frankenml_solution_v17_flat.zip` | 178461 | 31 | `969dc9d68767cdb3f7f5eda2a69f431b7facfd7aaf1fce8adea7e501b0e66210` |

Both ZIPs have unique flat root names, no directory-dependent members, only `.py` plus `requirements.txt`, valid CRC, and size below the 100 MB contract. All archived Python files compile under the current Python 3.12.3 interpreter. AST import inventory found no missing `frankenml_*` module in either ZIP. External imports are standard library or packages already present in the supplied requirements; v17 newly imports `scipy`, which is pinned there. No downloaded artifacts, repository files, config JSON, or skill Markdown are needed by the flat runtime. Static checks did not find an embedded OpenCode key prefix or the private gateway endpoint in either ZIP; this is a bounded check, not a complete secret audit.

The requirements file is byte-identical in v7, v17 and `official/requirements.txt` (748 bytes). The copy at `/mnt/c/Users/doly2/Downloads/frankenml_solution_v17_flat.zip` has the same v17 SHA above.

Byte-identical modules: `frankenml_features.py`, `frankenml_journal.py`, `frankenml_paths.py`, `frankenml_submission_state.py`, `requirements.txt`, `solution.py`.

## Entry, filesystem and subprocess contract

- Both `solution.py` files are identical (6,935 bytes). Both implement `python3 solution.py task.md`, resolve the first positional argument, locate output through the same `frankenml_paths.py`, launch a flat `python -m frankenml_engine` child with the archive directory on `PYTHONPATH`, and put runtime evidence next to the task. Neither requires custom mandatory CLI flags or a development checkout.
- The platform-contract document says the uploader copies root Python files plus requirements into the task directory. Both actual archives satisfy that format. The official task files require UTF-8 comma-separated `submission.csv` beside `task.md`, columns `id,site_eui` or `id,attack_cat`, exact test row order, finite numeric regression values or declared string classification labels. No entry/output-path change between v7 and v17 conflicts with this contract.
- Supervisor resource logic, aggregate process monitoring, affinity handling and signal cleanup are identical. Defaults remain 10,620 seconds, eight threads, 26,000 MiB (subject to detected cgroup reduction), seed 2026, ensemble/refit enabled. The only config changes are default maximum primary trials 36→72 and LLM loop `legacy`→`adaptive`.
- The sandbox diff is one additional read-only allowance for `/proc/self/statm`, needed by CatBoost's own RSS query. No new write or network permission is introduced by that diff. Platform `/proc`, kernel or cgroup differences cannot be reconstructed without execution evidence.
- Submission-provenance verification is identical. It validates run/task/output identity, CSV hash, selected model evidence and weights. An emergency prior alone is **not** accepted as a trained submission; it leads to a nonzero failure status. A verified validation-trained checkpoint **is** allowed to finish successfully without every model receiving a full-data refit. Thus exit 0 establishes a trained artifact, not sufficient predictive quality or guaranteed full refit.

## LLM environment, SDK and graceful degradation

Both versions read `OPENAI_API_KEY`, `OPENAI_BASE_URL`, `OPENAI_MODEL` from the execution environment, with no default substitute model. Both use `AsyncOpenAI` and `chat.completions.create`, matching the baseline endpoint/SDK method. Both use `max_retries=0`, bounded wrapper retries and an actual total request timeout of at most 180 seconds. Those controls differ from the minimal baseline example, but are already present in last-good v7; they are not a newly introduced v17 wire incompatibility.

`request_parts` is byte-identical (function SHA256 `79bc67d90eec03dd0052e5a36dc37f52f74b08d61156e64513abac3e4164f7d2`) and `response_parts` is byte-identical (function SHA256 `3e7d8b5860f5f390cc0ce236d05379bcf538e28e22030c01a0a5dd716d981a5b`). Requests use model/messages and leave temperature, reasoning controls and server output-token limits unspecified. The organizer baseline uses native function tools; FrankenML's structured JSON planning is its own architecture, and already used this request shape in v7.

V17 adds optional `default_headers=transport_headers(...)`. With the shipped default `FRANKEN_LLM_PROVIDER_HEADERS=none`, this produces an empty additional header mapping. The installed pinned OpenAI SDK supports `default_headers`. OpenCode routing activates only via an explicit environment opt-in and accepts only its restricted HTTPS endpoint; no OpenCode header mode or private API configuration is embedded in the ZIP. There is no evidence that the platform set that opt-in. A mismatched opt-in would reject the request and be logged as an LLM error, not prove a platform CSV failure.

Both versions default to 12 API attempts and 64,000 observed output tokens; these are local accounting limits, not fields sent as `max_tokens`. V17 increases the planner payload context cap from 12,000 to 18,000 characters, adds a larger vocabulary/skill context and stricter structured evidence requirements, and changes scheduling to adaptive. These can change provider latency, schema rejection, proposal acceptance and the trained candidate sequence. They were not replayed against the platform's actual Qwen response stream in this audit. Local MiniMax runs do not establish Qwen behavior. Missing credentials, API rejection, timeouts or repeated schema errors can leave the built-in search running, so “Успешно” alone does not establish that any useful LLM candidate was trained.

## Confirmed quality hazard versus unconfirmed platform cause

The separate synthetic classification investigation establishes that v17 finalization can replace a better selected ensemble with an affordable, completely refitted but substantially worse subset. Its saved control-flow probe has inner Macro F1 1.0 before refit and 0.0 after publishing a cheap member. It uses synthetic probabilities and mocked worker outcomes, not actual platform predictions. The corresponding archived v7 keeps the stronger member's previous predictions when its full refit is unavailable. This is a concrete new v17 behavior capable of producing a technically valid but poor artifact. It remains **unconfirmed** that the historical Boosters run reached this branch. The parent is addressing it in new current source; both reviewed ZIPs remain unchanged.

Other quality differences—extra models, domain weighting, family-diverse ensemble selection, changed refit reserve and stricter refit completeness—can change predictions without violating the runtime contract. The classification/regression audits own their detailed model review. This runtime audit does not attribute the zero to any one of them.

## Why a successful run can legitimately score zero

The official case PDF, Appendix 3, page 18, explicitly states that quality at or below the baseline receives zero; page 19 gives equal weight to the two public task scores. The locally transcribed formulas are regression `100 * max(0, 1 - RMSE/B_RMSE)` and classification `100 * max(0, (MacroF1-B_F1)/(1-B_F1))`. Accordingly, a valid finite CSV and an exit code of zero can still receive zero normalized quality points. Zero points are not synonymous with raw Macro F1=0, a constant prediction, a crash, a missing CSV or a timeout. The numeric baseline thresholds and the platform's per-task raw metrics are unavailable, so the normalization cannot be inverted into actual model quality. A displayed 0 may also be rounded; the precise UI representation is unknown.

The reported 1024 seconds is below the unchanged 10,620-second default. A shorter run is possible from finite search exhaustion, API/token/iteration limits or other termination logic; elapsed time alone identifies none of these. It is not evidence of a new 1024-second timeout in the code.

## Already-completed local controls, not platform reproduction

The parent ran exact archives on all supplied regression training/features with shipped defaults except LLM disabled. Saved control reports show:

| Archive | Exit | Runtime seconds | Successful / attempted primary trials | Successful refits | Source / inputs unchanged | Official test quality measured |
|---|---:|---:|---:|---:|---|---|
| v7 | 0 | 186.596 | 33 / 36 | 3 | true / true | false |
| v17 | 0 | 223.254 | 46 / 46 | 3 | true / true | false |

Both reports mark the submission verified and full-data refit complete. They demonstrate that these exact regression archive/input combinations produce trained, valid artifacts in the local environment. They do not reproduce the original provider behavior, hidden labels, platform baseline thresholds, all environment settings or historical platform run. Classification controls were still running when this report was assembled; no outcome is inferred for them.

## Benchmark readiness and work boundary

The new six-case v18 harness is ready: `scripts/run_v18_full_budget.py`, `scripts/v18_benchmark_adapter.py`, `tests/test_v18_full_budget.py`; 21 synthetic tests passed. It seals source/dependencies/inputs/settings/provider, requires all 12 completion and prediction origins before one-time outer evaluation, supports RMSE/Macro F1/ROC AUC/ARI, and preserves failures. The combined manifest SHA is `edb8d805c4a480ae046ea71c3e043ac844d290af86b1edf86b08fe283a75a0b4`; all six case input/evaluator byte hashes and label separation were independently checked without loading evaluator arrays. The planned long v18 benchmark was **not launched by this reviewer** and is on hold per the parent's priority change. No new source release is claimed fixed by these runtime checks.

## Source member hashes (inside the actual ZIPs)

| Member | v7 SHA256 | v17 SHA256 |
|---|---|---|
| `solution.py` | `36b46d7a6196263d8c7653c82d2d422006b77d56542f14bba3993a5416beb8f9` | `36b46d7a6196263d8c7653c82d2d422006b77d56542f14bba3993a5416beb8f9` |
| `frankenml_config.py` | `8e7b46bab51105c140ab90a638e7115f61cb776250ba09f2c14f4e9116b7520a` | `e3a4beee2ee7a7043951f1bb7a0b2853834fa534a78f15afbc43523db19129c4` |
| `frankenml_paths.py` | `a667f3d0099ffdd4f4ceebba5cf060b63361798af6b079a7c5ac3abb5c683c51` | `a667f3d0099ffdd4f4ceebba5cf060b63361798af6b079a7c5ac3abb5c683c51` |
| `frankenml_providers.py` | `d10a7689341c76a07c8ca1ae550a6cb855a13760ae6fe98c2ffa4b1238d8909b` | `2b14d313e8f7a37c679e30a2705fa5e93b3f7346436136cc6913e3cfb2a63f3e` |
| `frankenml_submission_state.py` | `b8aa54ea84ba06b555f719dde5616509fab88ef127bee1f6f9cf3dbbcb69090e` | `b8aa54ea84ba06b555f719dde5616509fab88ef127bee1f6f9cf3dbbcb69090e` |
| `frankenml_sandbox.py` | `c79e2eec7ae46d890319e66bd55f6ecc156ebf5c79d87a105cad896248ceb435` | `cd0fa44a5fe5604c9a951682256590a24ea7330fe26e6159e36f50e8f8689112` |
| `frankenml_llm.py` | `01e484ed48afaae251b8f2e3385b9efbe53e82ee80d4309625df140c817d53f5` | `53d411f582f5619b2483a25801673da92f85ccb28250d856a3a25ffd6b21d2dd` |
| `requirements.txt` | `9173b0388532fbd2a709e4f4b3029e3b9ccab685fce43a85261ffa1ba95efbe6` | `9173b0388532fbd2a709e4f4b3029e3b9ccab685fce43a85261ffa1ba95efbe6` |

## Evidence hashes at audit time

| File | SHA256 |
|---|---|
| `official/baseline.py` | `ecf66e8d7c054624eeca710c13e2b82c1ac22a03314db8a45ff1778fa16e372d` |
| `official/requirements.txt` | `9173b0388532fbd2a709e4f4b3029e3b9ccab685fce43a85261ffa1ba95efbe6` |
| `official/case.pdf` | `ed782a34f5bd8893f7175b997ca040cf89bbde63b1e56795ae73defa39c646b3` |
| `docs/SUBMISSION_REQUIREMENTS.md` | `dc37054738c2993f9283402b8e9b8eba894f52db3dc4f4bf2dd0666feec42d15` |
| `official/classification_task.md` | `eebb55ebb8deb8257a2c012330ecc015e8d3a0bc3619c40da6c2a6ab200709bf` |
| `official/regression_task.md` | `33f743ead4840336856cb9db8e25867f44512231beebff927326e8580e14d9d0` |
| `experiments/v17_platform_zero_20261021/public_controls/v7/regression/result.json` | `4876cb8de5d99d13ee37d2215eef2882b8ebfb011e7b3ab173be5135183f03cc` |
| `experiments/v17_platform_zero_20261021/public_controls/v17/regression/result.json` | `179b0fdd01dece12055d70bcd68c108450cc71b6cede12ed67209c2727846e3e` |
| `experiments/v17_platform_zero_20261021/classification_v17_refit_probe.json` | `9031309b8f11350e8ced5668bab5beeddfb67cd360261937a92cbf361e352a07` |
| `scripts/run_v18_full_budget.py` | `c457809f097e56d891d66204239767eb7d46aafb4c4139235e166f5c69ee5008` |
| `scripts/v18_benchmark_adapter.py` | `a9778c611b57b9b9e08e1a52090edd937abe4a025295dfac1cf2aeac131c4bf3` |
| `tests/test_v18_full_budget.py` | `442c21fda071513d665e368d2acd05c464d313c3a4f6866b26e3c4cc7177217d` |

Reproduce static checks by reading both ZIPs with `zipfile.ZipFile`, validating names/CRC, compiling each Python member under Python 3.12, comparing the listed members and extracting the named function source with `ast`. Read the official PDF pages 18–19 with `pdftotext -f 18 -l 19 -layout official/case.pdf -`. No model execution or private evaluator loading is needed for these checks.
