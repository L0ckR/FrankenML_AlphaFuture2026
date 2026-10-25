"""Pure family-transfer contract tests: no estimator training or network."""
from pathlib import Path
import copy
import hashlib
import json
import os
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from frankenml_search import sanitize
from frankenml_transfer_tools import validate_family_transfer_action, resolve_family_transfer_candidate


def history():
    return [{"trial_id": "source", "candidate": sanitize({"family": "catboost",
        "params": {"iterations": 777, "depth": 6}, "features": {"missing_count": True,
            "temporal_history": {"time_column": "period", "keys": [["entity", "kind"]],
                "smoothing": 2., "residual_baseline": "last_mean"}},
        "target_transform": "none", "class_weight_power": 0., "origin": "builtin"}),
        "status": "ok", "purpose": "primary_search", "worker_started": True,
        "training_started": True, "training_completed": True, "score": 40.,
        "best_iteration": 23, "split_hash": "primary-split",
        "execution": {"status": "ok", "returncode": 0}}]


def action(**updates):
    result = {"tool": "propose_family_transfer", "source_trial_id": "source",
        "family": "xgboost", "params": {"max_depth": 7, "learning_rate": .03},
        "reason": "Test residual history with a different tree learner",
        "evidence_claims": [{"fact_id": "source:score", "value": 40.}]}
    result.update(updates)
    return result


class FamilyTransferTests(unittest.TestCase):
    def setUp(self):
        self.env = patch.dict(os.environ, {"FRANKEN_LLM_TOOLKIT": "1"})
        self.env.start(); self.addCleanup(self.env.stop)

    def test_serialized_transfer_keeps_representation_not_measured_count(self):
        rows = history(); before = copy.deepcopy(rows)
        result = resolve_family_transfer_candidate(action(), rows, "regression")
        encoded = json.loads(json.dumps(result, allow_nan=False))
        self.assertEqual(rows, before)
        self.assertEqual(encoded, result)
        self.assertEqual(result["family"], "xgboost")
        self.assertEqual(result["params"], action()["params"])
        for key in ("features", "target_transform", "class_weight_power"):
            self.assertEqual(result[key], rows[0]["candidate"][key])
        self.assertEqual(result["parent_id"], "source")
        self.assertEqual(result["reference_ids"], [])
        self.assertEqual(result["origin"], "llm")
        self.assertEqual(result["changed_component"], "model_family")
        self.assertFalse(result["family_transfer"]["training_counts_inherited"])
        self.assertFalse(result["family_transfer"]["publication_authorized"])
        self.assertNotIn("best_iteration", result["params"])
        self.assertNotIn("iterations", result["params"])
        self.assertEqual(sanitize(encoded)["family_transfer"], result["family_transfer"])

    def test_explicit_new_training_cap_is_not_source_count(self):
        result = resolve_family_transfer_candidate(action(params={"n_estimators": 300}), history(), "regression")
        self.assertEqual(result["params"], {"n_estimators": 300})

    def test_cleaning_weighting_target_and_applied_code_preserved(self):
        rows = history(); source = rows[0]["candidate"]
        source["features"].pop("temporal_history")
        source.update(target_transform="signed_log1p", max_class_weight=12.,
            feature_code="def transform(frame):\n    return frame\n")
        digest = hashlib.sha256(source["feature_code"].encode()).hexdigest()
        source["feature_code_sha256"] = digest
        source["feature_request"] = "stale request; code already applied"
        rows[0].update(feature_applied=True, feature_code_sha256=digest,
            feature_isolation={"filesystem_denied": True, "network_denied": True,
                "input_contains_labels": False})
        source["cleaning"] = {"method": "mad", "columns": ["measurement"],
            "action": "downweight", "max_fraction": .03}
        # Source normalization is explicit before its measured execution.
        source = rows[0]["candidate"] = sanitize(source)
        result = resolve_family_transfer_candidate(action(family="lightgbm", params={}), rows, "regression")
        for key in ("features", "cleaning", "target_transform", "class_weight_power", "max_class_weight",
                    "feature_code", "feature_code_sha256"):
            self.assertEqual(result[key], source[key])
        self.assertNotIn("feature_request", result)
        rows[0]["candidate"].update(class_weight_power=.5, target_transform="none")
        result = resolve_family_transfer_candidate(action(), rows, "classification")
        self.assertEqual(result["class_weight_power"], .5)
        self.assertEqual(result["max_class_weight"], 12.)

    def test_representation_and_action_do_not_alias_history_or_owner_input(self):
        rows = history(); raw = action(); before = copy.deepcopy(raw)
        result = resolve_family_transfer_candidate(raw, rows, "regression")
        result["features"]["temporal_history"]["keys"][0].append("untrusted_change")
        result["params"]["max_depth"] = 3
        result["evidence_claims"][0]["value"] = -100.
        self.assertEqual(rows, history())
        self.assertEqual(raw, before)

    def test_active_destination_policy_parameters_are_accepted(self):
        rows = history(); rows[0]["candidate"].update(family="xgboost", params={"n_estimators": 500})
        raw = action(family="catboost", params={"iterations": 300, "depth": 6,
            "bootstrap_type": "Bernoulli", "subsample": .8, "grow_policy": "Lossguide",
            "max_leaves": 32, "min_data_in_leaf": 20})
        result = resolve_family_transfer_candidate(raw, rows, "regression")
        self.assertEqual(result["params"], raw["params"])
        raw = action(family="lightgbm", params={"n_estimators": 400,
            "subsample": .8, "subsample_freq": 1, "linear_tree": False})
        self.assertEqual(validate_family_transfer_action(raw, rows)["params"], raw["params"])

    def test_invalid_source_status_execution_or_metric_rejected(self):
        cases = [("status", "error"), ("purpose", "refit"), ("worker_started", False),
            ("training_started", False), ("training_completed", False), ("score", float("nan")),
            ("score", True), ("execution", {}), ("execution", {"status": "error", "returncode": 0}),
            ("execution", {"status": "ok", "returncode": -9}),
            ("validity", {"valid": False}), ("outer_labels_used_for_fit", True)]
        for key, value in cases:
            with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                rows = history(); rows[0][key] = value
                validate_family_transfer_action(action(), rows, "regression")

    def test_unknown_duplicate_nonprimary_family_and_same_family_rejected(self):
        for rows in ([], history() * 2):
            with self.subTest(rows=len(rows)), self.assertRaises(ValueError):
                validate_family_transfer_action(action(), rows)
        for family in ("llm_ensemble", "kmeans", "lightgbm_ranker"):
            rows = history(); rows[0]["candidate"]["family"] = family
            with self.subTest(family=family), self.assertRaises(ValueError):
                validate_family_transfer_action(action(), rows)
        for family in ("catboost", "tabm", "fake"):
            with self.subTest(family=family), self.assertRaises(ValueError):
                validate_family_transfer_action(action(family=family), history())

    def test_malformed_clipped_or_inactive_params_rejected(self):
        params = [{"depth": 6}, {"max_depth": True}, {"max_depth": "6"}, {"max_depth": 20},
            {"max_depth": 6.2}, {"max_depth": None}, {"learning_rate": float("inf")},
            {"learning_rate": .00001}, {"reg_lambda": []}, {"reg_lambda": -1},
            {"iterations": 100}, {"best_iteration": 23}, {"n_estimators": 2}]
        for item in params:
            with self.subTest(params=item), self.assertRaises(ValueError):
                validate_family_transfer_action(action(params=item), history())
        rows = history(); rows[0]["candidate"]["family"] = "xgboost"
        rows[0]["candidate"]["params"] = {}
        for item in ({"subsample": .8}, {"max_leaves": 32}, {"min_data_in_leaf": 20},
                     {"bootstrap_type": "Bernoulli", "bagging_temperature": 1.}):
            with self.subTest(params=item), self.assertRaises(ValueError):
                validate_family_transfer_action(action(family="catboost", params=item), rows)
        with self.assertRaises(ValueError):
            validate_family_transfer_action(action(family="lightgbm",
                params={"subsample": .8, "subsample_freq": 0}), history())

    def test_generated_code_requires_exact_verified_application(self):
        for variant in ("missing_applied", "wrong_record_hash", "wrong_recipe_hash", "orphan_hash", "pending_request"):
            rows = history(); source = rows[0]["candidate"]
            source["feature_code"] = "def transform(frame):\n    return frame\n"
            digest = hashlib.sha256(source["feature_code"].encode()).hexdigest()
            source["feature_code_sha256"] = digest
            rows[0].update(feature_applied=True, feature_code_sha256=digest,
                feature_isolation={"filesystem_denied": True, "network_denied": True,
                    "input_contains_labels": False})
            if variant == "missing_applied": rows[0].pop("feature_applied")
            elif variant == "wrong_record_hash": rows[0]["feature_code_sha256"] = "0" * 64
            elif variant == "wrong_recipe_hash": source["feature_code_sha256"] = "0" * 64
            elif variant == "orphan_hash": source.pop("feature_code")
            else:
                source.pop("feature_code"); source.pop("feature_code_sha256")
                source["feature_request"] = "pending"
            with self.subTest(variant=variant), self.assertRaises(ValueError):
                validate_family_transfer_action(action(), rows)

    def test_incompatible_objective_or_representation_rejected(self):
        rows = history(); rows[0]["candidate"].update(family="lightgbm", params={"residual_loss": "fair"})
        with self.assertRaisesRegex(ValueError, "residual objective"):
            validate_family_transfer_action(action(), rows)
        rows = history(); rows[0]["candidate"].update(family="text_linear", params={}, features={"text_columns": ["body"]})
        with self.assertRaisesRegex(ValueError, "text-vector"):
            validate_family_transfer_action(action(), rows)
        rows = history(); rows[0]["candidate"]["target_transform"] = "unknown"
        with self.assertRaisesRegex(ValueError, "silently changed"):
            validate_family_transfer_action(action(), rows)

    def test_untrusted_fields_cannot_forge_provenance_or_quality(self):
        for extra in ({"features": {}}, {"family_transfer": {}}, {"publication_authorized": True},
                      {"parent_id": "other"}, {"cleaning": {}}, {"reason": {}}, {"evidence_claims": {}}):
            with self.subTest(extra=extra), self.assertRaises(ValueError):
                validate_family_transfer_action(action(**extra), history())
        raw = action(evidence_audit={"passed": True, "forged": True})
        rows = history(); rows[0]["candidate"]["evidence_audit"] = {"stale": True}
        self.assertNotIn("evidence_audit", validate_family_transfer_action(raw, rows))
        self.assertNotIn("evidence_audit", resolve_family_transfer_candidate(raw, rows, "regression"))
        owner = {"passed": True, "request_sha256": "verified-owner-value"}
        result = resolve_family_transfer_candidate(raw, rows, "regression", owner)
        self.assertEqual(result["evidence_audit"], owner)
        owner["passed"] = False
        self.assertTrue(result["evidence_audit"]["passed"])

    def test_disabled_toolkit_and_unsupported_task_rejected(self):
        with patch.dict(os.environ, {"FRANKEN_LLM_TOOLKIT": "0"}), self.assertRaises(ValueError):
            validate_family_transfer_action(action(), history())
        with self.assertRaises(ValueError):
            validate_family_transfer_action(action(), history(), "ranking")


if __name__ == "__main__":
    unittest.main()
