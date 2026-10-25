"""Revision 2 of the data-free exact-archive planner wire check.

Default mode only prepares synthetic requests. --run-live must be explicitly
selected after review; credentials come from the inherited environment, never
arguments or files. There is one Planner.propose call per case, no outer retry.
Production's bounded schema repair remains visible and cannot turn a failed
first response into a passing first-response contract check.

--replay verifies existing revision-1 receipts offline into a NEW directory.
It preserves the original result and permits only bare JSON or one complete
JSON fence already handled by production. No prose or nested-object recovery.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import math
import os
import re
from pathlib import Path
import sys
import tempfile
import time
import zipfile


MODEL = "mimo-v2.6-flash"
ORIGINAL_HELPER_SHA = "4d8be7cabcc3a4e8d8e3f30b0680f66ea7402d14a5b77bb2b77025b3966bb436"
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


def parse_strict_response(text, module):
    """Whole-document presentation check followed by the exact production parser."""
    if not isinstance(text, str):
        raise ValueError("Response must be text")
    body, presentation = text.strip(), "bare_json"
    if body.startswith("```"):
        match = re.fullmatch(r"```(?:json)?[ \t]*\r?\n(.*?)\r?\n```", body, re.DOTALL)
        if not match or body.count("```") != 2:
            raise ValueError("Expected exactly one complete JSON fence")
        body, presentation = match.group(1), "single_json_fence"
    def unique_object(pairs):
        out = {}
        for key, value in pairs:
            if key in out:
                raise ValueError("Duplicate JSON key")
            out[key] = value
        return out
    def reject_constant(value):
        raise ValueError("Nonfinite JSON constant")
    strict = json.loads(body, object_pairs_hook=unique_object, parse_constant=reject_constant)
    def finite(value):
        if isinstance(value, float) and not math.isfinite(value):
            raise ValueError("Nonfinite JSON number")
        if isinstance(value, dict):
            for child in value.values():
                finite(child)
        elif isinstance(value, list):
            for child in value:
                finite(child)
    finite(strict)
    actual = module._extract_json(text)
    if actual != strict:
        raise ValueError("Production parser disagrees with the complete document")
    module.validate_planner_envelope(actual)
    return actual, presentation


def overall_status(results, live):
    """Prepared output is not live success; failed preparation has a failing exit."""
    return len(results) == len(CASES) and all(
        row.get("passed") is True if live else row.get("status") == "prepared_only"
        for row in results)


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
        raw, presentation = parse_strict_response(first.get("response", ""), module)
    except (ValueError, TypeError):
        raw, presentation = None, "rejected"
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
        "response_presentation": presentation,
        "semantic_and_evidence_valid": semantic_passed, "exact_model": exact_model,
        "request_count": len(requests), "response_count": len(responses),
        "schema_errors": planner.schema_errors, "accepted_candidates": len(accepted),
        "accepted_tool_actions": len(actions), "wall_seconds": time.monotonic()-started,
        "events_sha256": digest((directory/"llm_events.jsonl").read_bytes()),
        "request_sha256": [row.get("request_sha256") for row in requests],
        "response_statuses": [row.get("status") for row in responses],
        "rejections": dict(planner.candidate_rejections_by_reason)}


def replay_case(module, search, case, directory, original):
    """Replay exact synthetic intent, citations and normalization without any chat."""
    def require(condition, reason):
        if not condition:
            raise ValueError(reason)
    receipt_path = directory/(case+"_receipt.json")
    receipt = json.loads(receipt_path.read_text())
    require(receipt == next(row for row in original["cases"] if row["case"] == case), "Case receipt differs from original summary")
    events_path = directory/case/"llm_events.jsonl"
    require(digest(events_path.read_bytes()) == receipt["events_sha256"], "Changed event source")
    rows = [json.loads(line) for line in events_path.read_text().splitlines()]
    requests = [row for row in rows if row.get("event") == "request"]
    responses = [row for row in rows if row.get("event") == "response"]
    contexts = [row for row in rows if row.get("event") == "request_context"]
    require(len(requests) == len(responses) == len(contexts) == 1, "Not a first-attempt success")
    request, response, context = requests[0], responses[0], contexts[0]
    require(request["call"] == response["call"] == context["call"] == 1
        and request.get("retry") == response.get("retry") == 0, "Call identity mismatch")
    require(response.get("status") == "ok" and response.get("response_model") == MODEL
        and request.get("model_requested") == MODEL, "Wrong response status or model")
    require(request["request_sha256"] == response["request_sha256"]
        and receipt["request_sha256"] == [request["request_sha256"]], "Request identity mismatch")
    require(receipt.get("semantic_and_evidence_valid") is True and receipt.get("exact_model") is True
        and receipt.get("schema_errors") == 0 and not receipt.get("rejections"), "Original semantic acceptance failed")
    payload = context["payload"]
    content = json.dumps(payload, ensure_ascii=False, default=str, separators=(",", ":"))
    require(digest(content.encode()) == request["payload_sha256"] == context["payload_sha256"]
        == request["message_sha256"], "Payload or retry message changed")
    prepared = json.loads((directory/case/"prepared_request.json").read_text())
    system = prepared["system"]
    require(digest(system.encode()) == receipt["system_sha256"], "System prompt changed")
    body, _ = module.request_parts(request["api_format"], MODEL, "", "", system, content,
        request["requested_output_tokens"], request["thinking_mode"],
        output_limit_parameter=request["completion_limit_parameter"])
    require(digest(json.dumps(body, ensure_ascii=False).encode()) == request["request_sha256"], "Exact wire body mismatch")
    require(request["completion_limit_parameter"] == "max_completion_tokens"
        and request["requested_output_tokens"] == 8192, "Unexpected live wire policy")
    raw, presentation = parse_strict_response(response["response"], module)
    require(expected_shape(case, raw), "Unexpected response intent")
    values, actions = module.validate_planner_envelope(raw)
    history = synthetic_history(search.sanitize)
    from frankenml_context import resolve_recipe_override
    source = actions[0] if actions else values[0]
    audit = module.validate_evidence_claims(source, payload.get("observed_facts", []), require=True)
    require(audit.get("passed") is True, "Citation replay failed")
    facts_sha = module.request_evidence_summary(payload)["observed_facts_sha256"]
    binding = {"call": 1, "request_sha256": request["request_sha256"], "observed_facts_sha256": facts_sha}
    audit.update(binding)
    if actions:
        accepted = module.validate_research_action(source, history, task_type="regression")
        accepted["evidence_audit"] = audit
        logged = [row["action"] for row in rows if row.get("event") == "research_action_proposed"]
        require(logged == [accepted], "Accepted tool does not match the response")
        require(receipt.get("accepted_tool_actions") == 1 and receipt.get("accepted_candidates") == 0, "Tool acceptance count mismatch")
    else:
        resolved = resolve_recipe_override(source, history)
        accepted = module.sanitize_candidate(resolved)
        require(accepted is not None, "Candidate normalization failed")
        logged = [item for row in rows if row.get("event") == "proposals" for item in row.get("accepted", [])]
        require(len(logged) == 1 and all(logged[0].get(key) == value for key, value in accepted.items()), "Normalized candidate mismatch")
        require(logged[0].get("evidence_audit") == audit, "Accepted citation receipt mismatch")
        provenance = module.proposal_normalization_receipt(source, resolved, accepted, proposal_index=0, request=binding)
        require(logged[0].get("proposal_provenance") == provenance, "Candidate provenance mismatch")
        require(logged[0].get("effective_config") == module.effective_config(accepted, task_type="regression", metric="rmse"), "Effective recipe mismatch")
        require(receipt.get("accepted_candidates") == 1 and receipt.get("accepted_tool_actions") == 0, "Candidate acceptance count mismatch")
    return {"case": case, "passed": True, "response_presentation": presentation,
        "exact_production_parse_and_semantics": True, "first_attempt_valid": True,
        "original_passed": receipt["passed"], "original_raw_shape_valid": receipt["raw_shape_valid"],
        "original_case_receipt_sha256": digest(receipt_path.read_bytes()),
        "events_sha256": receipt["events_sha256"], "response_sha256": digest(response["response"].encode()),
        "request_sha256": request["request_sha256"], "model": MODEL,
        "wall_seconds": receipt["wall_seconds"], "api_calls_during_replay": 0,
        "model_fits": 0, "tools_executed": 0}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate", required=True, type=Path)
    parser.add_argument("--expected-sha256", required=True)
    parser.add_argument("--output", required=True, type=Path, help="New directory; never overwritten")
    parser.add_argument("--run-live", action="store_true", help="Only after explicit review; calls provider")
    parser.add_argument("--replay", type=Path, help="Offline replay of an existing revision-1 output directory")
    args = parser.parse_args()
    archive_sha = digest(args.candidate.read_bytes())
    if archive_sha != args.expected_sha256:
        parser.error("Candidate archive does not match the reviewed SHA256")
    if args.output.exists():
        parser.error("Output already exists; no automatic resume or repeat")
    if args.run_live and args.replay:
        parser.error("Replay cannot call the provider")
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
        original = None
        if args.replay:
            original_path = args.replay/"contract_check.json"
            original = json.loads(original_path.read_text())
            if (original.get("candidate_sha256") != archive_sha or original.get("source_sha256") != hashes
                    or original.get("helper_sha256") != ORIGINAL_HELPER_SHA or original.get("live_requested") is not True
                    or original.get("synthetic_only") is not True):
                parser.error("Original receipt is not the exact reviewed live revision-1 run")
            receipt.update(original_receipt_sha256=digest(original_path.read_bytes()),
                original_helper_sha256=ORIGINAL_HELPER_SHA, original_passed=original.get("passed"),
                api_calls_during_replay=0, mode="offline_presentation_replay",
                change_scope="Only bare JSON versus one complete JSON fence. Original receipts remain unchanged.")
        results = []
        for case in CASES:
            try:
                result = (replay_case(module, search, case, args.replay, original) if original is not None
                    else run_case(module, search, case, args.output/case, args.run_live))
            except Exception as exc:
                # Never print arbitrary provider/transport exception bodies.
                result = {"case": case, "passed": False, "status": "error", "error_type": type(exc).__name__}
            results.append(result)
            write_json(args.output/(case+"_receipt.json"), result)
        checked = args.run_live or original is not None
        success = overall_status(results, checked)
        receipt.update(cases=results, passed=success if checked else None, preparation_succeeded=success if not checked else None)
        write_json(args.output/"contract_check.json", receipt)
        print(json.dumps({"receipt": str((args.output/"contract_check.json").resolve()),
            "live_requested": args.run_live, "passed": receipt["passed"]}))
        return 0 if success else 1


if __name__ == "__main__":
    raise SystemExit(main())
