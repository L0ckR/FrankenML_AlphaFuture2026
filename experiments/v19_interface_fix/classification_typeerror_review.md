# V19 classification: raw diagnostic serialization failure

This is an infrastructure defect reproduced against the unchanged archive `frankenml_solution_v19_flat.zip`, SHA256 `01fe8383623da0db0f213fcad726e9d93424f7156fa0f60c1251ab61f87fca2f`. The active run, its source, inputs, protocol and outputs were not modified. No real model fits, external API calls, predictions, evaluator arrays or benchmark labels were used in this investigation.

## Observed trace and causal limit

The inspected live `toolkit_on/original_classification_shift` snapshot contains 27 `llm_degraded` events with `error=TypeError`, beginning at 624.884 seconds and ending at 1596.695 seconds in that snapshot. The first follows `t009_24f75c4e`. Its LLM journal contains only call 1 (`feature_hypothesis`) and call 2 (`feature_coder`); no ordinary planner request was logged. The run directory had no persisted research-memory archive when inspected. These are live snapshots, not final counts or an atomic capture. Exact paths, hashes and observation time are in [verification metadata](classification_typeerror_verification.json).

The event logger records only the exception class, so it cannot independently prove that every event has the same stack. The following deterministic defect is sufficient to explain the observed failure before ordinary planning; no conclusion about prediction quality or the platform score follows.

## Reproduced path

1. `frankenml_metrics.metric_summary`, lines 302–305 in the frozen source, obtains confusion indices from `np.nonzero(matrix)`. The count is converted to Python `int`, but `true_class_index` and `predicted_class_index` remain `numpy.int64`.
2. `Engine.run_trial` creates these diagnostics after reading the worker's JSON result, then retains the successful record in memory. It also writes evidence with `frankenml_journal.atomic_json`, whose `json_default` converts NumPy scalars to native JSON values.
3. Toolkit-enabled `Planner._compact_payload` passes the raw history to `research_memory_archive`. That function hashes each record through `sha256` → `canonical_json`. The new serializer had no `default=json_default`, so it raises `TypeError: Object of type int64 is not JSON serializable` before archive persistence and before the HTTP request.
4. Loading the written journal normalizes the integers and hides the defect. Replaying saved JSON therefore passed even though the live in-memory path failed. Disabling the toolkit bypasses this memory serialization path.

The [standalone reproduction](reproduce_classification_memory_typeerror.py) uses four synthetic classification rows, imports the exact pinned ZIP, and reproduces both the raw archive and Planner context errors. It also confirms that journal-roundtripped records and toolkit-disabled context construction succeed. It performs no training and pins CPU 0 / numeric threads 1.

```bash
.venv/bin/python experiments/v19_interface_fix/reproduce_classification_memory_typeerror.py
```

## Isolated correction prepared for independent review

Only `.local_setup/v19_revision_candidate` was changed:

| File | Minimal change |
|---|---|
| `src/frankenml_evidence_memory.py` | Reuse the existing journal `json_default` in canonical serialization, retaining sorted keys, compact separators and `allow_nan=False`. NumPy scalars/arrays and paths follow the existing journal contract; unsupported objects still raise instead of becoming strings. |
| `src/frankenml_metrics.py` | Convert both confusion indices to Python `int` at the producer. |
| `tests/test_evidence_serialization_v19_rev1.py` | Eight synthetic regression guards, including the real `Planner.propose` / context / memory / `_chat` path with only its transport stubbed. |

The separate [additional patch](v19_rev1_evidence_serialization.patch) contains exactly those two source files and the new test. It is relative to the recorded root baseline and excludes the three earlier atomic-code-removal files. SHA256: `b6f5ea82a16546ed6c4c5356da488c5303d131736c674427380e521fdf413377`. Full baseline/candidate hashes are in the verification metadata. No fix has been applied to the frozen running archive.

## Focused verification

All **8 tests passed in 0.142 seconds** on CPU 0 with numeric thread limits set to 1. The test invokes the real classification diagnostic producer on synthetic arrays, retains its raw successful record, calls the real Planner with toolkit off and on, and captures one mocked provider request per arm. Toolkit-on archive hashes match both the raw NumPy-containing history and the journal-roundtripped history. The delivered score remains numeric, and row counts remain integers. The transport is a local stub; there are zero live API calls or model fits.

Additional checks cover ordinary Python canonical-byte stability; deterministic string-key ordering; NumPy integer/float16/float32/float64/bool/array normalization; distinct bool, int, float and string encodings; rejection of NaN and both infinities; and rejection of unknown/complex objects. Invalid records still fail before the mocked provider is called. No blanket `default=str` or exception suppression was introduced. This preserves the existing journal-supported value semantics rather than accepting arbitrary Python objects or changing record-key conventions.

The first focused test run exposed a test assertion for a nonexistent `diagnostics.n_rows` fact ID. That assertion was corrected to inspect the actual allowlisted `synthetic:score` fact and the delivered numeric row-count field; production code was not changed to satisfy a fabricated fact schema. The final eight-test run above passed. Independent review and any broader candidate checks remain separate from this result; no benchmark rerun or quality claim is included.
