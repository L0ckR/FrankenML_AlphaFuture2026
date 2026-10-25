"""Data-free, exact-archive planner wire check. No estimator is ever fitted.

Default mode only prepares synthetic requests. --run-live must be explicitly
selected after review; credentials come from the inherited environment, never
arguments or files. There is one Planner.propose call per case, no outer retry.
Production's bounded schema repair remains visible and cannot turn a failed
first response into a passing first-response contract check.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import os
from pathlib import Path
import sys
import tempfile
import time
import zipfile


MODEL = "mimo-v2.6-flash"
CASES = {
    "child": "Propose exactly one child of synthetic_tree changing only its target transform to log1p. Cite synthetic_tree's score. Do not request a tool or other recipe changes.",
    "standalone": "Propose exactly one standalone linear model with alpha 2, no feature transforms, no target transform and class weight power zero. It must not inherit from a parent. Cite synthetic_tree's score. Do not request a tool.",
    "inspect_ensemble": "Request exactly one inspect_ensemble action for synthetic_tree and synthetic_other in that order, with weights 0.5 and 0.5. Cite synthetic_tree's score. Do not propose a candidate or execute a tool.",
}


def digest(value):
    return hashlib.sha256(value).hexdigest()


def write_json(path, value):
    with Path(path).open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")


def synthetic_history(sanitize):
    # These are protocol fixtures, explicitly labelled as such in the request.
    # No task rows, labels, predictions or actual benchmark scores are loaded.
    return [{"trial_id": name, "candidate": sanitize({"family": family,
            "params": {}, "features": {}, "target_transform": "none",
            "class_weight_power": 0., "origin": "builtin"}),
        "status": "ok", "score": score, "utility": -score, "origin": "builtin",
        "purpose": "primary_search", "worker_started": True, "training_started": True,
        "training_completed": True, "best_iteration": 20, "elapsed_seconds": 2.,
        "split_hash": "synthetic-protocol-fixture-not-a-dataset-split",
        "execution": {"status": "ok", "returncode": 0}}
        for name, family, score in (("synthetic_tree", "lightgbm", .42),
                                    ("synthetic_other", "catboost", .43))]


def expected_shape(case, raw):
    """Inspect the raw outer response and intent; never rescue a nested alias."""
    if not isinstance(raw, dict):
        return False
    key = "research_actions" if case == "inspect_ensemble" else "candidates"
    if set(raw) != {key} or not isinstance(raw[key], list) or len(raw[key]) != 1:
        return False
    value = raw[key][0]
    if not isinstance(value, dict):
        return False
    if case == "child":
        return (set(value) == {"parent_id", "overrides", "hypothesis", "evidence_claims"}
            and value["parent_id"] == "synthetic_tree"
            and value["overrides"] == {"target_transform": "log1p"})
    if case == "standalone":
        return (value.get("parent_id", "missing") is None and value.get("family") == "linear"
            and value.get("params") == {"alpha": 2} and value.get("features") == {}
            and value.get("target_transform") == "none" and value.get("class_weight_power") == 0
            and "overrides" not in value)
    return (value.get("tool") == "inspect_ensemble"
        and value.get("member_ids") == ["synthetic_tree", "synthetic_other"]
        and value.get("weights") == [.5, .5])


def run_case(module, search, case, directory, live):
    class SyntheticPlanner(module.Planner):
        def _compact_payload(self, *args, **kwargs):
            payload = super()._compact_payload(*args, **kwargs)
            # Change only the scenario requested, not the production system
            # prompt, parser, semantic validation or provider transport.
            payload["request"] += (" This is a synthetic protocol test, not a modelling experiment. "
                "All scores and training flags are fixtures; no model has been trained. " + CASES[case])
            return payload

    directory.mkdir()
    history = synthetic_history(search.sanitize)
    task = {"task_type": "regression", "metric": "rmse",
        "research_contract": "verified_evidence_v1",
        "description": "Synthetic protocol fixtures only; no real task data or model quality claims."}
    planner = SyntheticPlanner(task, directory, time.monotonic()+240., enabled=live, loop="adaptive")
    context = {"max_new_candidates": 1}
    profile = {"n_rows": 100, "n_features": 1, "numeric_columns": ["synthetic_x"],
               "categorical_columns": [], "text_columns": []}
    payload = planner._compact_payload(profile, history, history, 150., context)
    system = planner._system("planner")
    write_json(directory/"prepared_request.json", {"system": system, "payload": payload,
        "note": "Preparation preview; production recomputes its live budget immediately before sending."})
    receipt = {"case": case, "live_requested": live, "system_sha256": digest(system.encode()),
        "model_fits": 0, "tools_executed": 0, "benchmark_rows_sent": False}
    if not live:
        return {**receipt, "status": "prepared_only", "passed": None}
    started = time.monotonic()
    accepted = planner.propose(profile, history, history, 150., context)
    actions = planner.pending_research_actions
    events = [json.loads(line) for line in (directory/"llm_events.jsonl").read_text().splitlines()]
    requests = [row for row in events if row.get("event") == "request"]
    responses = [row for row in events if row.get("event") == "response"]
    first = responses[0] if responses else {}
    try:
        raw = json.loads(first.get("response", ""))
    except (ValueError, TypeError):
        raw = None
    shape = expected_shape(case, raw)
    objects = actions if case == "inspect_ensemble" else accepted
    semantic_passed = (len(objects) == 1 and len(accepted if case == "inspect_ensemble" else actions) == 0
        and objects[0].get("evidence_audit", {}).get("passed") is True)
    exact_model = (bool(requests) and bool(responses)
        and all(row.get("model_requested") == MODEL for row in requests)
        and all(row.get("response_model") == MODEL for row in responses))
    first_attempt = (len(requests) == len(responses) == 1 and first.get("retry") == 0
        and first.get("status") == "ok" and shape and semantic_passed)
    return {**receipt, "status": "completed", "passed": bool(first_attempt and exact_model),
        "first_attempt_valid": bool(first_attempt), "raw_shape_valid": shape,
        "semantic_and_evidence_valid": semantic_passed, "exact_model": exact_model,
        "request_count": len(requests), "response_count": len(responses),
        "schema_errors": planner.schema_errors, "accepted_candidates": len(accepted),
        "accepted_tool_actions": len(actions), "wall_seconds": time.monotonic()-started,
        "events_sha256": digest((directory/"llm_events.jsonl").read_bytes()),
        "request_sha256": [row.get("request_sha256") for row in requests],
        "response_statuses": [row.get("status") for row in responses],
        "rejections": dict(planner.candidate_rejections_by_reason)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate", required=True, type=Path)
    parser.add_argument("--expected-sha256", required=True)
    parser.add_argument("--output", required=True, type=Path, help="New directory; never overwritten")
    parser.add_argument("--run-live", action="store_true", help="Only after explicit review; calls provider")
    args = parser.parse_args()
    archive_sha = digest(args.candidate.read_bytes())
    if archive_sha != args.expected_sha256:
        parser.error("Candidate archive does not match the reviewed SHA256")
    if args.output.exists():
        parser.error("Output already exists; no automatic resume or repeat")
    if args.run_live and (os.environ.get("OPENAI_MODEL") != MODEL
            or not os.environ.get("OPENAI_API_KEY") or not os.environ.get("OPENAI_BASE_URL")):
        parser.error("Live mode requires an inherited MiMo provider environment")
    if any(name.startswith("frankenml_") for name in sys.modules):
        parser.error("Use a fresh interpreter to load the exact candidate")
    with tempfile.TemporaryDirectory(prefix="frankenml-planner-wire-") as temporary:
        path = Path(temporary)
        with zipfile.ZipFile(args.candidate) as archive:
            names = archive.namelist()
            if len(names) != len(set(names)) or any(Path(name).name != name or not name.endswith(".py") for name in names):
                parser.error("Expected a flat archive containing only unique Python files")
            hashes = {}
            for name in names:
                raw = archive.read(name)
                hashes[name] = digest(raw)
                (path/name).write_bytes(raw)
        sys.path.insert(0, str(path))
        module = importlib.import_module("frankenml_llm")
        search = importlib.import_module("frankenml_search")
        if args.run_live:
            from frankenml_providers import completion_limit_parameter
            if completion_limit_parameter(os.environ["OPENAI_BASE_URL"], MODEL) != "max_completion_tokens":
                parser.error("Live mode requires the exact capped MiMo route")
        args.output.mkdir(parents=True)
        receipt = {"schema_version": 1, "candidate_sha256": archive_sha,
            "helper_sha256": digest(Path(__file__).read_bytes()), "source_sha256": hashes,
            "live_requested": args.run_live, "synthetic_only": True, "model_fits": 0,
            "limitations": ["Tests protocol obedience, not search quality or benchmark metrics.",
                "Three directed shapes do not prove reliable behaviour in every natural search context.",
                "Existing bounded schema retries are logged but any retry fails the first-response check."]}
        results = []
        for case in CASES:
            try:
                result = run_case(module, search, case, args.output/case, args.run_live)
            except Exception as exc:
                # Never print arbitrary provider/transport exception bodies.
                result = {"case": case, "passed": False, "status": "error", "error_type": type(exc).__name__}
            results.append(result)
            write_json(args.output/(case+"_receipt.json"), result)
        receipt.update(cases=results, passed=all(row.get("passed") is True for row in results) if args.run_live else None)
        write_json(args.output/"contract_check.json", receipt)
        print(json.dumps({"receipt": str((args.output/"contract_check.json").resolve()),
            "live_requested": args.run_live, "passed": receipt["passed"]}))
        return 0 if not args.run_live or receipt["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
