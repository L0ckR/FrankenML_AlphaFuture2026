# Fix for eager1600 memory failure

Implemented in current source only; the frozen V20 archive and aborted study are immutable.

`Planner._compact_payload` and `Planner.review` now pass a lazy factory. `bound_payload` invokes it only if previous compaction still leaves pressure. `compact_research_memory` starts from1600, uses the measured required capacity when needed, and is bounded by the size of the existing valid memory view. It makes at most8 construction attempts and preserves that existing view if no smaller valid one is available. Archive bindings and omission counts remain exact.

Only the new `MemoryCapacityError` is recoverable. NaN/Infinity, unsupported objects, bad limit arguments, and other producer errors are not swallowed. Exact negative float values, required parent comparisons, source/page hashes, and review citation validation are unchanged.

Validation:5 focused tests (including8 actual mocked-SDK configurations),31 existing evidence tests and47 context/rejection tests passed. Independent reviewers also passed6 contract tests and reviewed the source. The saved exact live prefixes now all reach mocked HTTP; both previously failing prefixes passed. No model fitting, real transport, outer-label or prediction-array access was performed.

The original archive replay and traceback remain beside the new `current_reproduction.json`. `memory_fix.patch` contains only the three production-file changes. The new test file is separate.

Limitations: this does not establish a quality gain. The main memory still has its existing capacity bound. A separately observed pathological8k packer overshoot with120-character trial IDs predates this patch; this change does not increase any wire cap or weaken evidence validation. The actual live-trigger uses normal short IDs and18k; its original formatter failure is resolved in model-free replay.

## SHA256

- `src/frankenml_llm.py`: `ec7be5e2a22b6446abf5f7fdf66a9c63ce0a0e12caff761ed384786f91da2858`
- `src/frankenml_context.py`: `2df2b9a6b8a9d015d296ca59185bf3383c55e62e29518f6661bb14b991bc0bf4`
- `src/frankenml_evidence_memory.py`: `d7e62a82b4b233c2159903d15fad9ae363d4f6127f5a209a439651fee7bcba59`
- `tests/test_v20_memory_fallback.py`: `c9e363bde8925c43aa209508e78de0d3030f82f733987a8e3f1aed8e15a4ecaf`
