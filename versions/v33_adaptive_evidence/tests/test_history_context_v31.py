"""Real aggregate history diagnostics must survive the LLM context boundary."""
from __future__ import annotations

import copy
import json
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from frankenml_context import compact_history_diagnostics, compact_tool_result, decision_record, size
from frankenml_llm import compact_experiment
from frankenml_research import make_observed_facts, validate_evidence_claims
from frankenml_evidence_memory import sha256
from frankenml_supervised_features import TemporalHistoryEncoder


def real_history(fold=0, side="candidate", multiple_keys=False):
    train = pd.DataFrame({"time": [1, 1, 2, 2, 3, 3],
                          "entity": ["a", "b"] * 3, "kind": ["k"] * 6,
                          "zone": ["z1", "z2"] * 3})
    keys = [["entity", "kind"]]
    if multiple_keys:
        keys += [["entity", "zone"], ["kind", "zone"]]
    encoder = TemporalHistoryEncoder({"time_column": "time", "keys": keys}).fit(
        train, np.array([10., 15., 20., 22., 30., 35.]))
    query = pd.DataFrame({"time": [2 + 2 * fold] * 4,
                          "entity": ["a", "b", "unknown_1", "unknown_2"],
                          "kind": ["k"] * 4, "zone": ["z1", "z2", "z1", "z2"]})
    truth = np.array([10., 20., 30., 40.])
    error = np.array([1., -2., 3., -4.]) if side == "baseline" else np.array([.5, -1., 4., -5.])
    return encoder.validation_diagnostics(query, y_true=truth, predictions=truth + error * (fold + 1))


def record(history=None):
    return {"trial_id": "t010_history_residual", "status": "ok", "origin": "builtin",
            "score": 3.25, "utility": -3.25, "best_iteration": 143,
            "candidate": {"family": "xgboost", "target_transform": "none", "params": {
                "n_estimators": 1200, "learning_rate": .05, "max_depth": 7}, "features": {
                "temporal_history": {"time_column": "time", "keys": [["entity", "kind"]],
                                     "residual_baseline": "last_mean", "smoothing": 2.}}},
            "metadata": {"temporal_history": {"validation_diagnostics": history or real_history()}},
            "diagnostics": {"metric": "rmse", "rmse": 3.25, "mae": 2.625,
                            "scope": "adaptive_inner_validation"}}


def paired_result(multiple_keys=False):
    evaluations = {side: [] for side in ("baseline", "candidate")}
    for side, rows in evaluations.items():
        for fold in range(2):
            h = real_history(fold, side, multiple_keys=multiple_keys)
            identity = {"recipe": {"family": "lightgbm"}, "split_hash": str(fold) * 64,
                        "seed": 1, "threads": 1, "memory_mb": 1024, "time_cap_seconds": 30.}
            rows.append({"fold_id": f"temporal_{fold}",
                         "fit_trial_id": f"research_004_f{fold}_{side}",
                         "split_hash": str(fold) * 64, "status": "ok", "metric": "rmse",
                         "score": h["errors"]["overall"]["rmse"],
                         "source_record_sha256": sha256(["fixture", side, fold]),
                         "execution_identity": identity, "execution_identity_sha256": sha256(identity),
                         "time_cap_seconds": 30., "completion_evidence": {"complete": True},
                         "temporal_history_diagnostics": h})
    return {"trial_id": "research_004", "tool": "validate_recipe_pair", "status": "ok",
            "action": {"tool": "validate_recipe_pair", "trial_id": "t010_history_residual",
                       "baseline_trial_id": "t000_initial", "folds": 2,
                       "reason": "Check the measured residual correction on earlier windows."},
            "baseline_trial_id": "t000_initial", "new_training_performed": True,
            "per_fit_time_cap_seconds": 30., "evaluations": evaluations,
            "diagnostics": {"validation_audit": {"paired_folds": 2, "available": True,
                "mean_utility_gain": -.5, "min_utility_gain": -.75,
                "all_folds_improved": False, "statistical_significance_established": False,
                "scope": "earlier_temporal_windows_only", "folds": [
                    {"fold_id": "temporal_0", "utility_gain": -.25},
                    {"fold_id": "temporal_1", "utility_gain": -.75}]}}}


class HistoryContextTests(unittest.TestCase):
    def history_facts(self, payload):
        return {row["fact_id"]: row["value"] for row in make_observed_facts(payload)
                if "temporal_history." in row["fact_id"]}

    def assert_measured_group(self, delivered, original):
        for key in ("key_index", "cold_rows", "warm_rows", "period_depth_rows"):
            self.assertEqual(delivered[key], original[key])
        for group in ("cold", "warm"):
            for metric in ("rows", "rmse", "squared_error_fraction"):
                self.assertEqual(delivered["errors"][group][metric], original["errors"][group][metric])

    def test_inspect_trial_and_decision_record_keep_actual_measurements(self):
        raw = record()
        before = copy.deepcopy(raw)
        inspected = compact_experiment(raw)
        self.assertEqual(inspected["temporal_history_diagnostics"], raw["metadata"]["temporal_history"]["validation_diagnostics"])
        for source in (raw, inspected):
            for narrow in (False, True):
                delivered = decision_record(source, narrow=narrow)["temporal_history_diagnostics"]
                self.assert_measured_group(delivered["keys"][0], before["metadata"]["temporal_history"]["validation_diagnostics"]["keys"][0])
        tool = compact_tool_result({"trial_id": "inspect_010", "tool": "inspect_trial", "status": "ok",
                                   "retrieved_trial_id": raw["trial_id"], "experiment": inspected}, maximum=3200)
        self.assertLessEqual(size(tool), 3200)
        self.assert_measured_group(tool["experiment"]["temporal_history_diagnostics"]["keys"][0],
                                   before["metadata"]["temporal_history"]["validation_diagnostics"]["keys"][0])
        self.assertEqual(raw, before)

    def test_ordinary_paired_feedback_keeps_bound_window_and_explicit_omission_within_3200(self):
        raw = paired_result()
        before = copy.deepcopy(raw)
        delivered = compact_tool_result(raw, maximum=3200)
        self.assertLessEqual(size(delivered), 3200)
        folds = delivered.get("temporal_history_folds", [])
        self.assertGreater(len(folds), 0, "Provenance must not silently erase every cold/warm diagnosis")
        self.assertEqual(len(folds) + delivered.get("temporal_history_folds_omitted", {}).get("count", 0), 4)
        originals = {(side, row["fold_id"]): row for side, rows in raw["evaluations"].items() for row in rows}
        self.assertLessEqual({(row["side"], row["fold_id"]) for row in folds}, set(originals))
        for row in folds:
            original = originals[(row["side"], row["fold_id"])]
            self.assertEqual(row["fit_trial_id"], original["fit_trial_id"])
            self.assert_measured_group(row["history"]["keys"][0], original["temporal_history_diagnostics"]["keys"][0])
        self.assertFalse(delivered["diagnostics"]["validation_audit"]["statistical_significance_established"])
        self.assertEqual(raw, before)

    def test_paired_key_omission_is_explicit_and_keeps_primary_key_at_ordinary_budget(self):
        raw = paired_result(multiple_keys=True)
        delivered = compact_tool_result(raw, maximum=3200)
        self.assertLessEqual(size(delivered), 3200)
        folds = delivered.get("temporal_history_folds", [])
        self.assertGreater(len(folds), 0)
        for row in folds:
            original = next(r for r in raw["evaluations"][row["side"]] if r["fold_id"] == row["fold_id"])
            h = row["history"]
            self.assertEqual(h["omitted_keys"], 2)
            self.assertEqual(len(h["keys"]), 1)
            self.assert_measured_group(h["keys"][0], original["temporal_history_diagnostics"]["keys"][0])

    def test_smaller_budget_has_explicit_omission_and_no_invented_group_errors(self):
        raw = paired_result()
        delivered = compact_tool_result(raw, maximum=1200)
        self.assertLessEqual(size(delivered), 1200)
        visible = delivered.get("temporal_history_folds", [])
        omitted = delivered.get("temporal_history_folds_omitted", {})
        self.assertEqual(len(visible) + omitted.get("count", 0), 4)
        self.assertEqual(omitted.get("reason"), "context_budget")
        hidden = {(side, row["fold_id"]) for side, rows in raw["evaluations"].items() for row in rows}
        for row in visible:
            hidden.discard((row["side"], row["fold_id"]))
        hidden_ids = {row["fit_trial_id"] for side, rows in raw["evaluations"].items() for row in rows
                      if (side, row["fold_id"]) in hidden}
        self.assertEqual(set(omitted["fit_trial_ids"]), hidden_ids)
        self.assertEqual(len(omitted["sha256"]), 64)
        self.assertNotIn("errors", omitted)
        self.assertNotIn("rmse", omitted)

    def test_unavailable_and_empty_group_metrics_are_not_changed_to_numeric_results(self):
        unavailable = {"status": "unavailable", "reason": "diagnostic_error", "scope": "validation_only"}
        for narrow in (False, True):
            d = compact_history_diagnostics(unavailable, narrow=narrow)
            self.assertEqual(d["status"], "unavailable")
            self.assertEqual(d["keys"], [])
            self.assertNotIn("rmse", d)
        value = real_history()
        value["keys"][0]["errors"]["cold"] = {"rows": 0, "rmse": None, "mae": None,
                                                  "bias": None, "squared_error_fraction": 0.}
        d = compact_history_diagnostics(value)
        self.assertIsNone(d["keys"][0]["errors"]["cold"]["rmse"])
        self.assertIsNone(d["keys"][0]["errors"]["cold"]["bias"])
        json.dumps(d, allow_nan=False)

    def test_visible_history_facts_use_exact_fit_and_key_identity(self):
        raw = record(real_history(multiple_keys=True))
        inspected = compact_experiment(raw)
        # A projection may retain only key 2. It must not be reidentified as 0.
        inspected["temporal_history_diagnostics"]["keys"] = inspected["temporal_history_diagnostics"]["keys"][2:]
        tool = compact_tool_result({"trial_id": "inspect_010", "tool": "inspect_trial", "status": "ok",
                                   "experiment": inspected}, maximum=3200)
        direct = decision_record(inspected)
        payload = {"evidence": [direct], "research_results": [tool]}
        facts = self.history_facts(payload)
        prefix = raw["trial_id"] + ":temporal_history.key.2."
        source = inspected["temporal_history_diagnostics"]["keys"][0]
        self.assertEqual(facts[prefix + "cold_rows"], source["cold_rows"])
        self.assertEqual(facts[prefix + "period_depth_rows.1"], source["period_depth_rows"]["1"])
        self.assertEqual(facts[prefix + "warm.rmse"], source["errors"]["warm"]["rmse"])
        self.assertTrue(all(fact.startswith(prefix) for fact in facts))
        audit = validate_evidence_claims({"evidence_claims": [
            {"fact_id": prefix + "warm.rmse", "value": source["errors"]["warm"]["rmse"]}]}, make_observed_facts(payload))
        self.assertTrue(audit["passed"])

    def test_paired_facts_only_come_from_visible_fits_not_omitted_or_raw_metadata(self):
        raw = paired_result()
        delivered = compact_tool_result(raw, maximum=12000)
        facts = self.history_facts({"research_results": [delivered]})
        self.assertEqual({fact.split(":", 1)[0] for fact in facts}, {raw["trial_id"]})
        for side, rows in raw["evaluations"].items():
            for fold in rows:
                prefix = raw["trial_id"] + ":secondary." + side + "." + fold["fold_id"] + ".temporal_history.key.0."
                original = fold["temporal_history_diagnostics"]["keys"][0]
                self.assertEqual(facts[prefix + "cold.rmse"], original["errors"]["cold"]["rmse"])
                self.assertEqual(facts[prefix + "warm.squared_error_fraction"], original["errors"]["warm"]["squared_error_fraction"])
        omitted = compact_tool_result(raw, maximum=1200)
        self.assertFalse(self.history_facts({"research_results": [omitted]}))
        self.assertFalse(self.history_facts({"evidence": [record()], "research_results": [raw]}),
                         "Raw metadata and unprojected evaluation arrays must not become hidden facts")
        self.assertFalse(any("mae" in fact for fact in facts), "The paired compact view omitted MAE")

    def test_conflicting_null_nonfinite_and_boolean_history_numbers_are_not_citable(self):
        visible = decision_record(compact_experiment(record()))
        conflict = copy.deepcopy(visible)
        conflict["temporal_history_diagnostics"]["keys"][0]["warm_rows"] += 1
        prefix = visible["trial_id"] + ":temporal_history.key.0."
        facts = self.history_facts({"evidence": [visible, conflict]})
        self.assertNotIn(prefix + "warm_rows", facts)
        self.assertIn(prefix + "cold_rows", facts)
        malformed = copy.deepcopy(visible)
        key = malformed["temporal_history_diagnostics"]["keys"][0]
        key["cold_rows"] = True
        key["errors"]["cold"].update(rmse=float("inf"), mae=None, bias=float("nan"))
        malformed["temporal_history_diagnostics"].update(external_rmse=1., publication_authorized=True)
        facts = self.history_facts({"evidence": [malformed]})
        for name in ("cold_rows", "cold.rmse", "cold.mae", "cold.bias"):
            self.assertNotIn(prefix + name, facts)
        self.assertIn(prefix + "warm.rmse", facts)
        self.assertFalse(any("external" in fact or "publication" in fact for fact in facts))
        malformed["temporal_history_diagnostics"]["status"] = "unavailable"
        self.assertFalse(self.history_facts({"evidence": [malformed]}))

    def test_unbound_secondary_aliases_cannot_mint_facts_and_primary_keys_stay_bounded(self):
        history = real_history(multiple_keys=True)
        hidden = copy.deepcopy(history["keys"][0])
        hidden["errors"]["warm"]["rmse"] = 98765.
        history["keys"].append(hidden)
        folds = [{"side": "candidate", "fold_id": str(i), "fit_trial_id": f"actual_fit_{i}",
                  "history": copy.deepcopy(history)} for i in range(9)]
        facts = self.history_facts({"research_results": [{"trial_id": "paired", "temporal_history_folds": folds}]})
        self.assertFalse(facts, "A fold projection without result/source/split hashes is not a citable result")
        primary = self.history_facts({"evidence": [{"trial_id": "primary", "temporal_history_diagnostics": history}]})
        self.assertLessEqual(len(primary), 3 * 16)
        self.assertNotIn(98765., primary.values())


if __name__ == "__main__":
    unittest.main()
