"""Live role-contract diagnostic, with real isolated features and matched fits.

This is a functional diagnostic, not a primary quality experiment. The harness
specifies one formula; the remote LLM must author its Python implementation.
Only the reused development training labels are used by the trusted ML worker.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def source_hash():
    value = hashlib.sha256()
    for path in sorted([ROOT / "solution.py", *(ROOT / "frankenml").glob("*.py")]):
        value.update(path.name.encode())
        value.update(path.read_bytes())
    return value.hexdigest()


def file_hash(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--key-file", type=Path, required=True)
    parser.add_argument("--tag", default="coder_contract_v2")
    args = parser.parse_args()
    if not args.tag.replace("_", "").replace("-", "").isalnum():
        raise ValueError("Use an alphanumeric diagnostic tag")
    source = ROOT / "benchmarks/work/regression/llm_offline"
    work = ROOT / "validation" / args.tag
    work.mkdir(parents=True, exist_ok=False)
    task_dir = work / "task"
    task_dir.mkdir()
    inputs = {}
    for filename in ("task.md", "train.csv", "test.csv", "data_dictionary.csv", "sample_submission.csv"):
        original, destination = source / filename, task_dir / filename
        shutil.copy2(original, destination)
        inputs[filename] = file_hash(destination)
    key = args.key_file.read_text().strip()
    if not key:
        raise ValueError("Empty API key")
    os.environ.update(
        OPENAI_API_KEY=key, OPENAI_MODEL="qwen3.8-max",
        OPENAI_BASE_URL="https://opencode.ai/inference/go/anthropic/v1",
        FRANKEN_LLM_API_FORMAT="anthropic_messages", FRANKEN_LLM_USE_ENV_PROXY="1",
        FRANKEN_LLM_THINKING="disabled", FRANKEN_LLM_LOOP="adaptive",
        FRANKEN_LLM_MAX_CALLS="3", FRANKEN_LLM_MAX_TOKENS="8000",
        FRANKEN_LLM_FEATURES="1", FRANKEN_LLM="1", FRANKEN_SECONDS="240",
        FRANKEN_THREADS="8", FRANKEN_MEMORY_MB="6500", FRANKEN_SEED="2026",
        FRANKEN_POLICY="portfolio", FRANKEN_MAX_TRIALS="2",
        OPENBLAS_NUM_THREADS="8", OMP_NUM_THREADS="8", MKL_NUM_THREADS="8")
    from frankenml.engine import Engine
    from frankenml.journal import atomic_json
    import numpy as np
    import pandas as pd

    started = time.monotonic()
    before = source_hash()
    engine = Engine(task_dir / "task.md", started)
    base = copy.deepcopy(engine.graph.drafts[0])
    base["origin"] = "builtin"
    base["hypothesis"] = "Matched diagnostic control: original first built-in recipe."
    proposed = copy.deepcopy(base)
    proposed["origin"] = "llm"
    proposed["parent_id"] = "coder_control"
    proposed["hypothesis"] = "Functional diagnostic of a live LLM-authored row formula; no quality claim."
    proposed["feature_request"] = (
        "Preserve every original column and add exactly one numeric column named degree_day_balance. "
        "Coerce heating_degree_days_c and cooling_degree_days_c to numbers, keeping missing values missing. "
        "For each row compute (heating_degree_days_c - cooling_degree_days_c) / "
        "(abs(heating_degree_days_c) + abs(cooling_degree_days_c) + 1). "
        "Use only those observed columns and this literal formula. Do not use calendar mappings or labels."
    )
    # A role-contract diagnostic does not need any local data values, aggregate
    # statistics, sample rows, measured scores, or the local task description.
    # Send only this explicitly authored two-field interface and literal formula.
    engine.planner.task = {
        "description": "Implement the literal row-wise formula in feature_request for the declared interface.",
        "task_type": "regression",
        "data_values_supplied": False,
    }
    coder_interface = {
        "columns": ["heating_degree_days_c", "cooling_degree_days_c"],
        "dtypes": {"heating_degree_days_c": "float64", "cooling_degree_days_c": "float64"},
    }
    atomic_json(work / "request.json", {
        "diagnostic_only": True, "request_origin": "harness-authored formula, LLM-authored implementation",
        "source_sha256": before, "input_sha256": inputs, "candidate": proposed,
        "max_seconds": 240, "max_http_attempts": 3, "matched_trial_seconds": 75,
        "transmitted_context": "harness-authored two-column interface, literal formula and built-in model recipe only",
        "dataset_values_or_samples_transmitted": False,
        "outer_labels_read": False, "independent_quality_estimate": None})
    coded = engine.planner.code_features(proposed, coder_interface, remaining_seconds=65)
    atomic_json(work / "coded_candidate.json", coded)
    records = []
    checks = {"source_unchanged": False, "live_feature_code_accepted": bool(coded.get("feature_code"))}
    if coded.get("feature_code"):
        for identifier, candidate in (("coder_control", base), ("coder_generated", coded)):
            record, valid, test = engine.run_trial(candidate, identifier, allowance=75)
            records.append(record)
        checks["both_models_trained"] = all(r.get("status") == "ok" and r.get("training_completed") for r in records)
        checks["generated_code_executed_and_applied"] = bool(records[-1].get("feature_executed") and records[-1].get("feature_applied"))
        checks["equal_split_seed_and_allowance"] = bool(records[0]["split_hash"] == records[1]["split_hash"])
        code_hash = hashlib.sha256(coded["feature_code"].encode()).hexdigest()
        frames = engine.feature_cache.get(code_hash + engine.split_hash)
        originals = [engine.task.X.iloc[engine.train_idx].reset_index(drop=True),
                     engine.task.X.iloc[engine.valid_idx].reset_index(drop=True), engine.task.X_test.copy()]
        formula_checks = []
        if frames:
            for original, changed in zip(originals, frames):
                h = pd.to_numeric(original["heating_degree_days_c"], errors="coerce").to_numpy(dtype=float)
                c = pd.to_numeric(original["cooling_degree_days_c"], errors="coerce").to_numpy(dtype=float)
                expected = (h - c) / (np.abs(h) + np.abs(c) + 1)
                extra = [column for column in changed if column not in original]
                formula_checks.append(bool(extra == ["degree_day_balance"] and
                    changed.index.equals(original.index) and
                    np.allclose(changed["degree_day_balance"].to_numpy(dtype=float), expected,
                                rtol=1e-9, atol=1e-9, equal_nan=True)))
        checks["formula_exact_on_train_validation_and_unlabelled_test"] = len(formula_checks) == 3 and all(formula_checks)
    checks["source_unchanged"] = before == source_hash()
    checks["within_diagnostic_deadline"] = time.monotonic() - started < 240
    events = engine.journal.events
    checks["isolation_attested"] = any(e.get("event") == "feature_module_checked" and
        isinstance(e.get("isolation"), dict) and e["isolation"].get("filesystem_denied") and
        e["isolation"].get("network_denied") for e in events)
    result = {
        "status": "passed" if all(checks.values()) else "failed", "diagnostic_only": True,
        "request_origin": "harness-authored formula, LLM-authored implementation",
        "source_sha256_before": before, "source_sha256_after": source_hash(),
        "wall_seconds": round(time.monotonic() - started, 3), "checks": checks,
        "outer_labels_read": False, "independent_quality_estimate": None,
        "run_directory": str(engine.directory.relative_to(ROOT)), "trials": records,
        "llm_usage": engine.planner.summary(),
        "observed_inner_rmse_change": (records[0]["score"] - records[1]["score"])
            if len(records) == 2 and all(r.get("status") == "ok" for r in records) else None,
        "interpretation": "A functional contract check. It does not select or validate the primary winner."
    }
    atomic_json(engine.directory / "trials.json", records)
    serialized = json.dumps(result, ensure_ascii=False, default=str, indent=2)
    if key in serialized:
        raise RuntimeError("Secret redaction check failed before result write")
    atomic_json(work / "result.json", result)
    print(json.dumps({k: result[k] for k in ("status", "wall_seconds", "checks", "observed_inner_rmse_change", "llm_usage")}, ensure_ascii=False), flush=True)
    return 0 if result["status"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
