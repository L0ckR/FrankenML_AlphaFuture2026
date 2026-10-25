"""Offline production admission supplement; never imports credentials or calls transport.

Raw live receipts are immutable inputs. Actual history is restricted to trial IDs
visible in the captured request and completed before that request. Synthetic tool
history is explicitly a fixture; none of its flags claim a real model fit.
"""
import argparse
import copy
import datetime
import hashlib
import json
import os
from pathlib import Path
import re
import statistics
import sys
import time
from unittest.mock import patch


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def record(path):
    return {"path": str(path), "sha256": sha(path)}


def dump_new(path, value):
    with path.open("x") as stream:
        stream.write(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def reconstruct_history(receipt, payload, out, measured_recipe):
    source = receipt.get("source")
    if source is None:
        rows = copy.deepcopy(payload.get("evidence", []))
        for row in rows:
            # Declared synthetic fixture only. No real execution is represented.
            row.update(worker_started=True, training_started=True, training_completed=True,
                       purpose="primary_search", execution={"status": "ok", "returncode": 0},
                       worker_isolation={"sandboxed": True, "filesystem_isolated": True,
                                         "network_isolated": True})
        proof = {"kind": "synthetic_complete_history_fixture_not_actual_fit",
                 "real_model_fits": 0, "ids": [row["trial_id"] for row in rows], "history": rows}
    else:
        logfile = Path(source["path"])
        assert sha(logfile) == source["sha256"], "Captured immutable source log changed"
        log = [json.loads(line) for line in logfile.read_text().splitlines()]
        context = next(row for row in log if row.get("event") == "request_context"
                       and row.get("call") == source["call"])
        captured = copy.deepcopy(context["payload"])
        assert source.get("projection") == "editable_parent_ids_ordinary_models_only"
        shown = {row["trial_id"]: row for row in captured.get("evidence", []) if row.get("trial_id")}
        original_ids = captured.get("parent_ids", [])
        assert all(trial_id in shown for trial_id in original_ids), "Parent lacks captured recipe"
        expected_ids = [trial_id for trial_id in original_ids
                        if (shown[trial_id].get("candidate") or {}).get("family") != "llm_ensemble"]
        assert source.get("original_parent_ids") == original_ids
        assert source.get("delivered_parent_ids") == expected_ids
        assert source.get("all_other_payload_fields_unchanged") is True
        captured["parent_ids"] = expected_ids
        assert captured == payload, "Declared parent-role projection changed unrelated payload fields"
        visible_ids = set(re.findall(r"\bt\d+_[0-9a-f]{8}\b", canonical(payload)))
        trialfile, eventfile = logfile.parent / "trials.json", logfile.parent / "events.jsonl"
        full = json.loads(trialfile.read_text())
        events = [json.loads(line) for line in eventfile.read_text().splitlines()]
        completed = {row["trial_id"]: row["wall_time"] for row in events
                     if row.get("event") in {"trial_complete", "trial_failed"}}
        rows = [copy.deepcopy(row) for row in full if row["trial_id"] in visible_ids]
        assert rows, "No captured history could be reconstructed"
        assert all(completed[row["trial_id"]] < context["time"] for row in rows), "Future history excluded"
        index = {row["trial_id"]: row for row in rows}
        assertions = []
        for shown in payload.get("evidence", []):
            actual = index[shown["trial_id"]]
            for field in ("status", "score", "utility"):
                if field in shown:
                    assert shown[field] == actual[field], "Captured numeric/status evidence changed"
            if shown.get("recipe_complete", True):
                assert shown["candidate"] == measured_recipe(actual), "Captured recipe differs from full record"
            assertions.append({"trial_id": shown["trial_id"], "numeric_fields_equal": True,
                               "recipe_equal_or_explicitly_incomplete": True})
        proof = {"kind": "actual_captured_ids_only", "sources": [record(logfile), record(trialfile), record(eventfile)],
                 "captured_call": source["call"], "captured_time": context["time"],
                 "declared_projection": source["projection"],
                 "original_parent_ids": original_ids, "delivered_parent_ids": expected_ids,
                 "all_other_payload_fields_unchanged": True,
                 "visible_ids": sorted(visible_ids), "reconstructed_ids": [row["trial_id"] for row in rows],
                 "all_completed_before_captured_request": True, "shown_evidence_checks": assertions,
                 "history": rows}
    path = out / (receipt["case"] + "_history.json")
    if path.exists():
        assert json.loads(path.read_text()) == proof, "Previously reconstructed history changed"
    else:
        dump_new(path, proof)
    return rows, record(path)


def replay(cell, out):
    from frankenml_context import measured_recipe
    from frankenml_llm import Planner, _extract_json, request_evidence_summary, validate_planner_envelope
    from frankenml_providers import request_parts, canonical_wire_sha256
    rawpath = cell / "receipt.json"
    raw = json.loads(rawpath.read_text())
    dest = out / (cell.name + ".json")
    if dest.exists():
        prior = json.loads(dest.read_text())
        assert prior["raw_receipt"]["sha256"] == sha(rawpath), "Raw receipt was rewritten"
        return prior
    payloadpath = cell / "payload.json"
    payload = json.loads(payloadpath.read_text())
    assert sha(payloadpath) == raw["payload_sha256"]
    result = {"schema": "v41_latency_full_production_guard_replay_v1", "case": raw["case"],
              "policy": raw["policy"], "raw_receipt": record(rawpath), "payload": record(payloadpath),
              "raw_helper_passed": raw["passed"], "wall_seconds": raw["wall_seconds"],
              "reasoning_tokens": raw.get("reasoning_tokens"), "api_calls": 0, "model_fits": 0,
              "external_data_read": False, "passed": False, "quality_claim": False}
    try:
        history, history_proof = reconstruct_history(raw, payload, out, measured_recipe)
        result["history_proof"] = history_proof
        if "visible_response" not in raw:
            result.update(status="transport_unavailable", error_type=raw.get("error_type"))
        elif raw.get("stop_reason") == "length":
            result.update(status="truncated_response")
        else:
            env = {"OPENAI_MODEL": "mimo-v2.6-flash", "OPENAI_BASE_URL": "https://opencode.ai/inference/go/openai/v1",
                   "FRANKEN_LLM_WIRE_POLICY": raw["policy"], "FRANKEN_LLM_TOOLKIT": "1",
                   "FRANKEN_LLM_THINKING": "default", "FRANKEN_BUDGET_MODE": "time"}
            # All methods invoked below are pure construction/admission; no _chat driver is used.
            with patch.dict(os.environ, env):
                planner = Planner(payload["task"], out / (cell.name + "_planner"),
                                  time.monotonic() + 10800, enabled=False, loop="adaptive")
            content = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
            body, _ = request_parts("chat_completions", env["OPENAI_MODEL"], "", planner.session_id,
                planner._system("planner"), content, 8192, "default",
                output_limit_parameter="max_completion_tokens", base_url=env["OPENAI_BASE_URL"], wire_policy=raw["policy"])
            assert canonical_wire_sha256(body) == raw["native_body_sha256"], "Replay wire differs from measured request"
            obj = _extract_json(raw["visible_response"])
            validate_planner_envelope(obj)
            request_hash = hashlib.sha256(json.dumps(body, ensure_ascii=False).encode()).hexdigest()
            facts_hash = request_evidence_summary(payload)["observed_facts_sha256"]
            planner._last_successful_request = {"call": 1, "request_sha256": request_hash,
                                                "observed_facts_sha256": facts_hash}
            parents = [row for row in history if row["trial_id"] in payload.get("parent_ids", [])]
            with patch.object(planner, "_compact_payload", return_value=copy.deepcopy(payload)):
                turn = planner._propose_steps(payload.get("profile", {}), history, parents, 9000,
                    {"max_new_candidates": payload.get("budget", {}).get("max_new_candidates", 1)})
                spec = next(turn)
                assert json.loads(spec.payload_json) == payload
                assert spec.system == body["messages"][0]["content"]
                try:
                    extra = turn.send(obj)
                    turn.close()
                    result["additional_role_requested"] = extra.purpose
                    accepted = []
                except StopIteration as done:
                    accepted = done.value or []
            actions, rejections = planner.pending_research_actions, planner._recent_proposal_rejections
            audits = [row.get("evidence_audit", {}) for row in accepted + actions]
            audits_bound = bool(audits) and all(a.get("passed") is True
                and a.get("request_sha256") == request_hash
                and a.get("observed_facts_sha256") == facts_hash for a in audits)
            provenance_bound = all(row.get("proposal_provenance", {}).get("request_sha256") == request_hash
                                   for row in accepted)
            passed = bool(accepted or actions) and not rejections and not result.get("additional_role_requested")
            result.update(status="accepted" if passed else "semantic_rejected", accepted=accepted, actions=actions,
                          rejections=rejections, citations_passed_and_bound=audits_bound,
                          ordinary_provenance_bound=provenance_bound,
                          reconstructed_production_request_sha256=request_hash,
                          native_wire_sha256_matches_live=True, delivered_payload_unchanged=True,
                          observed_facts_sha256=facts_hash,
                          passed=passed and audits_bound and provenance_bound)
    except Exception as exc:
        result.update(status="observer_error", error_type=type(exc).__name__, safe_reason=str(exc)[:500])
    dump_new(dest, result)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    source = args.output / "source_snapshot"
    binding = json.loads((args.output / "source_binding.json").read_text())
    for name, digest in binding["source_inventory"].items():
        assert sha(source / name) == digest
    sys.path.insert(0, str(source))
    rows = [replay(path.parent, args.output) for path in sorted(args.input.glob("*/receipt.json"))]
    summary = {}
    for policy in ("json_mode", "fast_json"):
        found = [row for row in rows if row["policy"] == policy]
        summary[policy] = {"available": len(found), "passed": sum(row["passed"] for row in found),
                           "statuses": [row["status"] for row in found],
                           "median_wall_seconds": statistics.median(row["wall_seconds"] for row in found) if found else None}
    complete = len(rows) == 12 and (args.input / "completed.json").exists()
    eligible = complete and summary["fast_json"]["passed"] == 6 and summary["fast_json"]["median_wall_seconds"] < summary["json_mode"]["median_wall_seconds"]
    output = {"schema": "v41_latency_full_guard_summary_v1", "complete": complete, "cells": len(rows),
              "summary": summary, "fast_json_meets_predeclared_corrected_rule": eligible,
              "source_binding": record(args.output / "source_binding.json"),
              "replay_script": record(Path(__file__).resolve()),
              "records": [record(args.output / (row["case"] + "__" + row["policy"] + ".json")) for row in rows],
              "raw_receipts_unchanged": True, "api_calls": 0, "model_fits": 0, "quality_claim": False,
              "limitation": "Small sequential paired diagnostic, with explicit synthetic fixtures; no future latency, quality, or timeout-rate guarantee."}
    number = len(list(args.output.glob("summary_*.json"))) + 1
    dest = args.output / ("summary_%03d.json" % number)
    dump_new(dest, output)
    print(json.dumps({"path": str(dest), "sha256": sha(dest), "complete": complete, "summary": summary,
                      "fast_json_meets_predeclared_corrected_rule": eligible}, ensure_ascii=False))


if __name__ == "__main__":
    main()
