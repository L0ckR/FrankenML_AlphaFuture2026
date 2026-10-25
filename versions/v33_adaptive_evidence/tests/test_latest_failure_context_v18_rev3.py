"""Synthetic context-pressure regressions; no data files, model fits or network."""
from __future__ import annotations

import copy
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
import time
import unittest
from unittest.mock import AsyncMock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from frankenml_context import latest_execution_failure, measured_recipe, resolve_recipe_override, size
from frankenml_llm import Planner, compact_experiment, request_evidence_summary


def successful(identifier, columns=4):
    candidate = {"family": "histgb", "params": {"max_iter": 80, "max_features": 1.0},
                 "features": {"selected_columns": [f"sensor_{i:04d}" for i in range(columns)]}}
    return {"trial_id": identifier, "status": "ok", "origin": "builtin", "score": .61,
            "utility": .61, "candidate": candidate, "effective_config": copy.deepcopy(candidate),
            "diagnostics": {"macro_f1": .61, "per_class": [
                {"class_index": 0, "support": 13, "precision": .25, "recall": .2, "f1": 2/9},
                {"class_index": 1, "support": 57, "precision": .8, "recall": .9, "f1": 1.44/1.7}]}}


def failed(parent, identifier="failure", columns=None):
    row = copy.deepcopy(parent)
    row.update({"trial_id": identifier, "status": "error", "origin": "llm", "score": None,
                "utility": None, "training_completed": False,
                "failure": {"category": "worker_execution", "exception_type": "RuntimeError"},
                "error": ("Traceback: unrelated frame\n" * 80
                          + "example.InvalidParameterError: parameter max_features requires float; got int 1.\n")})
    row["candidate"]["parent_id"] = parent["trial_id"]
    row["candidate"]["features"]["log_skew"] = True
    if columns is not None:
        row["candidate"]["features"]["selected_columns"] = [f"field_{i:05d}" for i in range(columns)]
    row["effective_config"] = copy.deepcopy(row["candidate"])
    row["effective_config"]["params"]["max_features"] = 1
    row.pop("diagnostics")
    return row


def inspected(row, number):
    return {"trial_id": f"research_{number}", "tool": "inspect_trial", "status": "ok",
            "retrieved_trial_id": row["trial_id"], "experiment": compact_experiment(row)}


class LatestFailureContextRev3Tests(unittest.TestCase):
    def test_requested_type_and_inner_error_survive_without_claiming_quality(self):
        parent = successful("parent")
        broken = failed(parent)
        history = [parent, broken]
        original = copy.deepcopy(history)
        block = latest_execution_failure(history)
        self.assertEqual(history, original)
        self.assertLessEqual(size(block), 2600)
        self.assertFalse(block["quality_measured"])
        self.assertFalse(block["failure"]["quality_measured"])
        self.assertEqual(block["exception_type"], "example.InvalidParameterError")
        self.assertIn("requires float; got int 1", block["error"])
        self.assertEqual(block["error_sha256"], hashlib.sha256(broken["error"].encode()).hexdigest())
        diff = block["requested_effective_diff"]["changes"][0]
        self.assertEqual((diff["path"], diff["requested_type"], diff["effective_type"]),
                         ("params.max_features", "float", "int"))
        self.assertNotEqual(block["requested_recipe_sha256"], block["effective_recipe_sha256"])
        self.assertEqual(block["candidate"], measured_recipe({"candidate": broken["candidate"]}))
        self.assertEqual(block["successful_parent_id"], "parent")
        recovered = resolve_recipe_override(block["parent_recovery"]["use_exact_parent_override"], history)
        self.assertNotIn("log_skew", recovered["features"])
        self.assertIn("does not recreate", block["parent_recovery"]["scope"])

    def test_large_failed_recipe_is_explicitly_missing_and_never_override_parent(self):
        parent = successful("parent")
        broken = failed(parent, columns=4000)
        block = latest_execution_failure([parent, broken])
        self.assertLessEqual(size(block), 2600)
        self.assertFalse(block["recipe_complete"])
        self.assertIsNone(block["candidate"])
        self.assertEqual(block["recipe_missing"]["sha256"], block["requested_recipe_sha256"])
        self.assertNotIn("use_exact_parent_override", block["recipe_missing"])
        self.assertEqual(block["parent_recovery"]["use_exact_parent_override"]["parent_id"], "parent")
        self.assertEqual(block["requested_effective_diff"]["changes"][0]["requested_type"], "float")
        self.assertTrue(block["requested_effective_diff"]["scan_truncated"])

    def test_last_failure_is_found_outside_recent_window_and_no_parent_is_invented(self):
        parent = successful("parent")
        first, last = failed(parent, "first"), failed(parent, "last")
        last["candidate"]["parent_id"] = "unknown"
        history = [parent, first, last] + [successful(f"later_{i}") for i in range(6)]
        block = latest_execution_failure(history)
        self.assertEqual(block["trial_id"], "last")
        self.assertFalse(block["successful_parent_verified"])
        self.assertIsNone(block["successful_parent_id"])
        self.assertNotIn("parent_recovery", block)
        last["candidate"]["parent_id"] = "first"
        self.assertIsNone(latest_execution_failure(history)["successful_parent_id"])
        self.assertIsNone(latest_execution_failure([parent]))

    def test_depth_limited_diff_does_not_claim_complete_inspection(self):
        parent = successful("parent")
        broken = failed(parent)
        nested = {"leaf": 1.0}
        for _ in range(15):
            nested = {"nested": nested}
        broken["candidate"]["features"]["nested"] = copy.deepcopy(nested)
        broken["effective_config"]["features"]["nested"] = copy.deepcopy(nested)
        block = latest_execution_failure([parent, broken])
        self.assertTrue(block["requested_effective_diff"]["scan_truncated"])
        self.assertEqual(block["requested_effective_diff"]["changes"][0]["path"], "params.max_features")

    def test_planner_pressure_preserves_actionable_failure_without_tool_budget(self):
        for cap in (8000, 18000):
            with self.subTest(cap=cap), tempfile.TemporaryDirectory() as directory:
                parents = [successful("best", 900), successful("second", 900)]
                broken = failed(parents[0], columns=1800)
                history = parents + [broken] + [successful(f"later_{i}", 100) for i in range(6)]
                original = copy.deepcopy(history)
                with patch.dict(os.environ, {"FRANKEN_LLM_CONTEXT_CHARS": str(cap)}, clear=True):
                    planner = Planner({"task_type": "classification", "metric": "macro_f1"},
                                      Path(directory), time.monotonic() + 60, enabled=False, loop="adaptive")
                    payload = planner._compact_payload(
                        {"columns": [f"feature_{i}" for i in range(120)]}, history, parents, 30.,
                        {"research_results": [inspected(parents[0], 0), inspected(parents[1], 1)],
                         "llm_budget": {"can_start_research": False, "can_start_codegen": False}})
                self.assertEqual(history, original)
                self.assertLessEqual(size(payload), cap)
                block = payload["latest_execution_failure"]
                self.assertEqual(block["trial_id"], "failure")
                self.assertEqual(block["successful_parent_id"], "best")
                self.assertIn("requires float", block["error"])
                self.assertEqual(block["requested_effective_diff"]["changes"][0]["effective_type"], "int")
                self.assertTrue(request_evidence_summary(payload)["has_execution_error"])
                self.assertFalse(payload["llm_budget"]["can_start_research"])
                self.assertFalse(payload["llm_budget"]["can_start_codegen"])
                self.assertTrue(any(f["fact_id"] == "failure:status" for f in payload["observed_facts"]))

    def test_final_review_receives_latest_failure_after_consecutive_errors(self):
        for cap in (8000, 18000):
            with self.subTest(cap=cap), tempfile.TemporaryDirectory() as directory:
                parents = [successful("best", 700), successful("second", 700)]
                errors = [failed(parents[0], f"failure_{i}", columns=1500) for i in range(2)]
                with patch.dict(os.environ, {"FRANKEN_LLM_CONTEXT_CHARS": str(cap)}, clear=True):
                    planner = Planner({"task_type": "classification", "metric": "macro_f1"},
                                      Path(directory), time.monotonic() + 60, enabled=False, loop="adaptive")
                    captured = []
                    def chat(purpose, payload, **kwargs):
                        captured.append((purpose, copy.deepcopy(payload)))
                        return {}
                    with patch.object(planner, "_chat", side_effect=chat):
                        planner.review({}, parents + errors, parents, 30.,
                                       [inspected(parents[0], 0), inspected(parents[1], 1)])
                self.assertEqual(captured[0][0], "review")
                payload = captured[0][1]
                self.assertLessEqual(size(payload), cap)
                self.assertEqual(payload["latest_execution_failure"]["trial_id"], "failure_1")
                self.assertIn("failure_1", payload["review_requirements"]["reviewed_trial_ids"])
                self.assertIn("No new experiments", payload["request"])

    def test_actual_mocked_delivery_retains_failure_and_records_payload_hash(self):
        settings = {"OPENAI_API_KEY": "unit-test-placeholder", "OPENAI_MODEL": "unit-model",
                    "OPENAI_BASE_URL": "https://unit.invalid/v1", "FRANKEN_LLM_CONTEXT_CHARS": "8000"}
        response = {"choices": [{"message": {"content": '{"candidates":[]}'}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 20, "completion_tokens": 10}}
        with tempfile.TemporaryDirectory() as directory, patch.dict(os.environ, settings, clear=True):
            parent = successful("parent", 900)
            error = failed(parent, columns=1500)
            planner = Planner({"task_type": "classification", "metric": "macro_f1"},
                              Path(directory), time.monotonic() + 60, enabled=True, loop="adaptive")
            payload = planner._compact_payload({}, [parent, error], [parent], 30., {})
            with patch.object(planner, "_sdk_chat", new=AsyncMock(return_value=response)) as sdk:
                self.assertEqual(planner._chat("planner", payload, remaining_seconds=30.), {"candidates": []})
            sent = json.JSONDecoder().raw_decode(sdk.call_args.args[0]["messages"][-1]["content"])[0]
            logs = [json.loads(line) for line in (Path(directory) / "llm_events.jsonl").read_text().splitlines()]
        self.assertLessEqual(size(sent), 8000)
        self.assertEqual(sent["latest_execution_failure"]["trial_id"], "failure")
        self.assertIn("requires float", sent["latest_execution_failure"]["error"])
        context = next(row for row in logs if row["event"] == "request_context")
        self.assertEqual(context["payload"], sent)
        self.assertEqual(context["payload_sha256"], hashlib.sha256(
            json.dumps(sent, ensure_ascii=False, default=str).encode()).hexdigest())


if __name__ == "__main__":
    unittest.main()
