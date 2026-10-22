# V20 pre-HTTP planning failure: read-only diagnosis

Confirmed infrastructure/context bug in frozen archive `777b292daa00c3bd65fbcf50690828775ec8520d8e3f940ae34f637aa143bb1b`. No production, runner, input, archive, or active-run files were changed. No API, model fit, input/prediction/evaluator array, or outer metric was used.

## Evidence and reproduction

The saved live snapshot contains **25** `llm_degraded` events with `ValueError`, beginning at 175.597 seconds. Calls 1–5 reached the provider successfully; the repeated failures happened before a new request was logged. A later automatic secondary check was followed by successful call 6, so this is a state-dependent interruption, not evidence of an exhausted or unavailable provider.

The full local replay and captured source JSON are retained under `.local_setup/v20_work/llm_degraded_diagnosis/`; run that directory's `reproduce.py` with the repository Python. This committed directory contains the compact diagnosis and hashes only. It verifies the exact archive and captured JSON hashes, loads only that extracted archive, replaces `_chat` with an in-process empty-response stub, and replays real `Planner.propose` with logged trial/research prefixes and the same utility-ranked parents. It makes zero transport calls and trains zero models. Remaining wall time/portfolio budget is synthetic; it is not implicated in the failing formatter.

| Prefix | Research results | 1600-char fallback | Mock chat boundary |
| --- | ---: | --- | --- |
| Through t009, 10 primary records | 2 | 1599 chars, succeeds | reached |
| Through t010, 11 primary records | 2 | protected admission view 1602 chars, raises | not reached |
| Through t035, 36 primary records | 2 | same 1602-char failure | not reached |
| Same 36 records after automatic research_002 | 3 | 1577 chars, succeeds | reached |

The main memory with `limit=4000` succeeds for every replay prefix. The failing prefix produces a valid 2958-character main memory. The error is not from decision-state construction: that guarded block is later and is never reached in the failing call.

## Exact call chain

`Engine._ask` → `Planner.propose` → `_compact_payload` (archive line 1271) → eager argument `research_memory(..., limit=1600)` → `frankenml_evidence_memory.py:238`, raising:

> ValueError: limit cannot hold the protected exact latest LLM parent comparison

Python evaluates the fallback argument before entering `bound_payload`. The 1600-character fallback therefore becomes a prerequisite for **every** adaptive toolkit-on request, including the configured 18000-character context, whether a fallback is needed or not. `_ask` catches this and emits only the exception type; the HTTP budget is not charged, but the planning round/evidence counter has already advanced. Later builtin fits generate new planning attempts against the same failing memory shape.

The specific boundary is ordinary JSON size, not malformed evidence: t010 changes the latest comparison to a negative float delta whose rendered text is longer. The adverse-code-ablation summary still retains its longer baseline ID and baseline-source kind. After automatic research_002, the first protected adverse summary becomes the shorter current-primary comparison, permitting 1577 characters and explaining recovery without a source or provider change.

## Minimal future-fix proposal (not applied)

1. Do not eagerly require a fixed 1600-character fallback when a larger valid memory is already available. Construct a pressure fallback only when needed, with a defined failure/overflow path that retains mandatory adverse/latest facts and explicit omissions.
2. Define a bounded minimum representation for these protected facts rather than assuming all valid IDs, negative floats, and criterion statuses fit exactly 1600. Avoid truncating exact measurements or silently dropping negative evidence.
3. Preserve a concise exception stage/message/trace artifact for pre-HTTP planning failures. Do not classify them as provider errors or successful LLM decisions.
4. Add model-free regression tests for this exact size boundary, both signs/float lengths, long valid IDs/ablation identity, 8k/18k contexts, and toolkit off/on. Assert a mock HTTP boundary is reached when a valid full payload fits and that required negative/latest facts remain visible.

This proves a planning interruption in this run. It does not prove a quality loss, does not establish a fix's effectiveness, and does not authorize retrying or changing a frozen study. Study disposition belongs to the root protocol owner.

## Artifacts and hashes

- `snapshot_identity.json`: source run and immutable JSON snapshot SHA256 values.
- `reproduction.json`: four real-Planner prefix replays and exact formatter boundary evidence.
- `traceback.txt`: actual failing stack from extracted archive.
- `summary.json`: compact machine-readable finding.

- `frankenml_llm.py`: `5b79d1f26bb7f251aefa6003be19966b5cfe1addb2bd3b304f7b54ed8282d0ef`
- `frankenml_evidence_memory.py`: `08e7011affbe83143f5cf0cf9badf08277ccc2a39f3cb902216b6b4133fbb33c`
- `frankenml_engine.py`: `825be1f42efcf92e768236c12d532fd6ff4e668243374ea702eb714616c1fdda`
