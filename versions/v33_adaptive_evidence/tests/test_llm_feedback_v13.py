"""Feedback contracts and real aggregate errors; no provider calls or heldouts."""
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

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from frankenml_diagnostics import feature_error_slices, query_error_summary
from frankenml_llm import (Planner, compact_experiment, compact_profile,
                           measured_parent_comparisons, request_evidence_summary,
                           sanitize_candidate)
from frankenml_search import FAMILIES, PARAMS


def record(trial_id="t0", score=1., utility=-1., parent_id=None):
    return {"trial_id": trial_id, "status": "ok", "score": score, "utility": utility,
            "candidate": {"family": "lightgbm", "params": {"num_leaves": 31},
                          "features": {}, "target_transform": "none", "class_weight_power": 0.,
                          "parent_id": parent_id},
            "diagnostics": {"feature_error_slices": {"available": True, "baseline_loss": 2.,
                             "slices": [{"feature": "x", "kind": "numeric", "count": 20,
                                         "mean_loss": 5., "slice": "[1, +inf)"}]}}}


class FeedbackContractTests(unittest.TestCase):
    def planner(self, directory):
        return Planner({"task_type": "regression", "metric": "rmse"}, Path(directory),
                       time.monotonic() + 120, enabled=True, loop="adaptive")

    def test_all_executor_families_are_available_to_llm_and_preserve_parameters(self):
        for family in FAMILIES:
            params = {key: 3 for key in PARAMS[family]}
            candidate = sanitize_candidate({"family": family, "params": params,
                                            "target_transform": "signed_log1p"})
            self.assertIsNotNone(candidate, family)
            self.assertEqual(candidate["params"], params)
            self.assertEqual(candidate["target_transform"], "signed_log1p")
        self.assertIsNone(sanitize_candidate({"family": "external_arbitrary_code"}))

    def test_task_route_metadata_survives_compaction(self):
        source = {"columns": ["review"], "dtypes": {"review": "object"},
                  "task_type": "clustering", "text_columns": ["review"],
                  "selection_metric": "silhouette", "selection_kind": "fixed_geometry_validation",
                  "label_available": False, "task_metadata": {"n_clusters": 3}}
        compact = compact_profile(source)
        for key in ("task_type", "text_columns", "selection_metric", "selection_kind", "label_available", "task_metadata"):
            self.assertEqual(compact[key], source[key])

    def test_measured_parent_deltas_report_bad_children_and_actual_components(self):
        parent = record()
        child = record("t1", score=1.2, utility=-1.2, parent_id="t0")
        child["candidate"]["feature_code"] = "def transform(X):\n    return X.copy()\n"
        delta = measured_parent_comparisons([parent, child])[0]
        self.assertAlmostEqual(delta["utility_delta"], -.2)
        self.assertEqual(delta["changed_components"], ["generated_features"])
        self.assertIn("not independent", delta["interpretation"])
        child["candidate"]["params"]["num_leaves"] = 63
        self.assertEqual(measured_parent_comparisons([parent, child])[0]["changed_components"],
                         ["model_parameters", "generated_features"])
        child["status"] = "error"
        self.assertEqual(measured_parent_comparisons([parent, child]), [])

    def test_feature_diagnosis_is_passed_in_compact_experiment(self):
        source = record()
        compact = compact_experiment(source)
        self.assertEqual(compact["diagnostics"]["feature_error_slices"], source["diagnostics"]["feature_error_slices"])

    def test_evidence_summary_contains_actual_payload_metadata_only(self):
        parent = record()
        payload = {"evidence": [parent], "parent_ids": ["t0"], "recent_ids": ["t0"],
                   "profile": {"feature_sample_records": [{"private_text": "PRIVATE_ROW_VALUE"}]},
                   "error": "PRIVATE_ERROR_MESSAGE"}
        summary = request_evidence_summary(payload)
        self.assertTrue(summary["has_feature_error_slices"])
        self.assertTrue(summary["has_execution_error"])
        self.assertEqual(summary["error_sha256"], hashlib.sha256(payload["error"].encode()).hexdigest())
        self.assertNotIn("PRIVATE_", json.dumps(summary))
        payload["evidence"][0].pop("diagnostics")
        self.assertFalse(request_evidence_summary(payload)["has_feature_error_slices"])

    def test_new_family_parent_can_trigger_actual_coder_proposal(self):
        settings = {"OPENAI_API_KEY": "unit-test-placeholder", "OPENAI_MODEL": "unit-model",
                    "OPENAI_BASE_URL": "https://unit.invalid/v1"}
        with tempfile.TemporaryDirectory() as directory, patch.dict(os.environ, settings, clear=True):
            planner = self.planner(directory)
            parent = record()
            parent["candidate"]["family"] = "text_linear"
            parent["candidate"]["params"] = {"C": 4.}
            with patch.object(planner, "_chat", return_value={"feature_request": "Add row text length", "hypothesis": "Long reviews have higher measured loss"}):
                proposal = planner.propose_code({"columns": ["review"]}, parent, 30.)
            self.assertEqual(proposal["family"], "text_linear")
            self.assertEqual(proposal["params"], parent["candidate"]["params"])
            self.assertEqual(proposal["parent_id"], "t0")
            self.assertEqual(proposal["changed_component"], "generated_features")
            from frankenml_llm_vocabulary import experiment_vocabulary
            # The production prompt now exposes only this task's executable
            # route; ranking/anomaly learners are not regression capabilities.
            for family in experiment_vocabulary("regression")["model_parameters"]["by_family"]:
                self.assertIn(family, planner._system("planner"))

    def test_provider_request_event_proves_feedback_without_logging_prompt(self):
        settings = {"OPENAI_API_KEY": "unit-test-placeholder", "OPENAI_MODEL": "unit-model",
                    "OPENAI_BASE_URL": "https://unit.invalid/v1"}
        response = {"model": "unit-model", "choices": [{"message": {"content": '{"candidates":[]}'}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 100, "completion_tokens": 8}}
        with tempfile.TemporaryDirectory() as directory, patch.dict(os.environ, settings, clear=True):
            planner = self.planner(directory)
            parent = record()
            child = record("t1", .8, -.8, "t0")
            child["candidate"]["params"]["num_leaves"] = 63
            payload = planner._compact_payload({"columns": ["x"]}, [parent, child], [child], 60., {})
            with patch.object(planner, "_sdk_chat", AsyncMock(return_value=response)) as sdk:
                result = planner._chat("planner", payload, remaining_seconds=30.)
            self.assertEqual(result, {"candidates": []})
            self.assertEqual(sdk.await_count, 1)
            events = [json.loads(line) for line in (Path(directory) / "llm_events.jsonl").read_text().splitlines()]
            request = next(event for event in events if event["event"] == "request")
            # Budget clocks are refreshed at dispatch. Hash the exact SDK
            # bytes, not a differently serialized pre-dispatch snapshot.
            delivered = sdk.call_args.args[0]["messages"][-1]["content"]
            expected = hashlib.sha256(delivered.encode()).hexdigest()
            self.assertEqual(request["payload_sha256"], expected)
            self.assertEqual(request["message_sha256"], expected)
            self.assertEqual(json.loads(delivered)["observed_facts"], payload["observed_facts"])
            self.assertTrue(request["evidence_summary"]["has_feature_error_slices"])
            self.assertAlmostEqual(request["evidence_summary"]["parent_comparisons"][0]["utility_delta"], .2)
            self.assertNotIn("unit-test-placeholder", json.dumps(events))

    def test_feature_and_repair_evidence_include_the_real_parent(self):
        parent = record()
        hypothesis = request_evidence_summary({"measured_parent": compact_experiment(parent)})
        self.assertEqual(hypothesis["trial_evidence"][0]["trial_id"], "t0")
        coder = request_evidence_summary({"candidate": {"parent_id": "t0"}})
        self.assertEqual(coder["candidate_parent_id"], "t0")
        repair = request_evidence_summary({"validation_error": "Invalid axis"})
        self.assertTrue(repair["has_execution_error"])

    def test_compact_context_retains_real_error_feedback_under_normal_pressure(self):
        columns = [f"measurement_{index}" for index in range(45)]
        profile = {"columns": columns, "dtypes": {name: "float64" for name in columns},
                   "dictionary": [{"column": name, "description": "A measured quantity " * 10} for name in columns]}
        history = [record(f"t{index}", score=1-index*.01, utility=-1+index*.01,
                          parent_id=f"t{index-1}" if index else None) for index in range(8)]
        for index, row in enumerate(history):
            row["candidate"]["params"]["num_leaves"] += index
        with tempfile.TemporaryDirectory() as directory, patch.dict(os.environ, {"FRANKEN_LLM_CONTEXT_CHARS": "12000"}):
            planner = self.planner(directory)
            payload = planner._compact_payload(profile, history, history[-2:], 120., {})
        self.assertLessEqual(len(json.dumps(payload, ensure_ascii=False, default=str,
                                           separators=(",", ":"))), 12000)
        evidence = request_evidence_summary(payload)
        self.assertTrue(evidence["has_feature_error_slices"])
        self.assertTrue(evidence["parent_comparisons"])
        self.assertIn("t7", [item["trial_id"] for item in evidence["trial_evidence"]])


class ErrorSliceTests(unittest.TestCase):
    def test_numeric_error_slices_find_the_difficult_range_using_train_boundaries(self):
        X = pd.DataFrame({"measurement": np.arange(120, dtype=float)})
        y = np.zeros(120)
        prediction = np.where(X.measurement >= 90, 10., 1.)
        result = feature_error_slices(X, X, y, prediction, task_type="regression", metric="rmse")
        first = result["slices"][0]
        self.assertEqual(first["feature"], "measurement")
        self.assertEqual(first["count"], 30)
        self.assertEqual(first["mean_loss"], 100.)
        self.assertIn("89.25", first["slice"])
        self.assertEqual(result["boundaries_fit_on"], "training_features_only")
        shifted = X.copy()
        shifted.loc[90:, "measurement"] += 10000
        repeated = feature_error_slices(X, shifted, y, prediction, task_type="regression", metric="rmse")
        self.assertEqual(first["slice"], repeated["slices"][0]["slice"])
        json.dumps(result, allow_nan=False)

    def test_classification_single_class_slices_use_explicit_logloss(self):
        X = pd.DataFrame({"channel": ["normal"] * 60 + ["hard"] * 40})
        y = np.ones(100, dtype=int)
        p = np.array([.9] * 60 + [.1] * 40)
        result = feature_error_slices(X, X, y, np.column_stack([1-p, p]),
                                      task_type="classification", metric="roc_auc")
        self.assertEqual(result["loss_name"], "per_row_log_loss")
        self.assertEqual(result["primary_metric"], "roc_auc")
        self.assertEqual(result["slices"][0]["slice"], "equals hard")
        self.assertAlmostEqual(result["slices"][0]["mean_loss"], -np.log(.1))

    def test_text_slices_expose_length_errors_without_copying_documents(self):
        text = ["UNIQUE_PRIVATE_DOCUMENT " * k for k in range(1, 81)]
        X = pd.DataFrame({"review": text})
        pred = np.array([1.] * 60 + [5.] * 20)
        result = feature_error_slices(X, X, np.zeros(80), pred, task_type="regression", metric="mae", text_columns=["review"])
        self.assertEqual(result["loss_name"], "absolute_residual")
        self.assertTrue(any(row["kind"].startswith("text_") for row in result["slices"]))
        self.assertNotIn("UNIQUE_PRIVATE_DOCUMENT", json.dumps(result))

    def test_rmsle_uses_log_residual_and_rejects_invalid_domain(self):
        X = pd.DataFrame({"x": np.arange(100)})
        y = np.arange(100, dtype=float)
        pred = y + 10
        result = feature_error_slices(X, X, y, pred, task_type="regression", metric="rmsle")
        self.assertEqual(result["loss_name"], "squared_log_residual")
        self.assertAlmostEqual(result["baseline_loss"], np.mean((np.log1p(pred)-np.log1p(y))**2))
        with self.assertRaisesRegex(ValueError, "nonnegative"):
            feature_error_slices(X, X, y, -pred, task_type="regression", metric="rmsle")

    def test_small_slices_and_unavailable_labels_do_not_fabricate_evidence(self):
        X = pd.DataFrame({"x": np.arange(12)})
        result = feature_error_slices(X, X, np.zeros(12), np.ones(12), task_type="regression", metric="rmse")
        self.assertEqual(result["slices"], [])
        self.assertFalse(feature_error_slices(X, X, None, np.ones(12), task_type="anomaly_detection", metric="roc_auc")["available"])

    def test_ranking_feedback_aggregates_queries_without_identifiers(self):
        result = query_error_summary([2, 0, 0, 2, 1], [1, 0, 1, 0, .5],
                                     ["PRIVATE_QUERY_A"]*2 + ["PRIVATE_QUERY_B"]*3, "ndcg@10")
        self.assertEqual(result["queries"], 2)
        self.assertLess(result["mean_ndcg"], 1.)
        self.assertEqual(result["by_query_size"][0]["query_count"], 2)
        self.assertNotIn("PRIVATE_QUERY", json.dumps(result))


if __name__ == "__main__":
    unittest.main()
