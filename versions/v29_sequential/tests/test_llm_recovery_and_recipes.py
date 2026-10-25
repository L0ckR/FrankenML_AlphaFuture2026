"""Regression tests for observed V28 failures; no provider access/model fitting."""
import copy
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import AsyncMock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import frankenml_llm as llm
from frankenml_context import resolve_recipe_override
from frankenml_llm_recovery import classify_failure, retry_after_seconds


def response(text='{"candidates":[]}'):
    return {"model": "synthetic", "choices": [{"message": {"content": text}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 10}}


class HTTPFailure(Exception):
    def __init__(self, status, headers=None, code=None):
        super().__init__("synthetic provider failure")
        self.status_code = status
        self.code = code
        self.response = type("Response", (), {"headers": headers or {}})()


class RecoveryTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.env = patch.dict(os.environ, {"OPENAI_API_KEY": "synthetic-key", "OPENAI_MODEL": "synthetic",
            "OPENAI_BASE_URL": "https://invalid.example/v1"}, clear=True)
        self.env.start()
        self.now = 100.
        self.clock = patch.object(llm.time, "monotonic", side_effect=lambda: self.now)
        self.clock.start()
        self.p = llm.Planner({"task_type": "classification", "metric": "macro_f1"},
            Path(self.directory.name), 1000., loop="adaptive")

    def tearDown(self):
        self.clock.stop()
        self.env.stop()
        self.directory.cleanup()

    def test_four_timeouts_do_not_permanently_disable_planner(self):
        with patch.object(self.p, "_sdk_chat", AsyncMock(side_effect=TimeoutError("synthetic"))) as sdk, \
                patch.object(llm.time, "sleep", side_effect=AssertionError("owner must not sleep")):
            for _ in range(4):
                self.assertIsNone(self.p._chat("planner", {}, system="JSON"))
                self.assertFalse(self.p.available)
                self.assertGreater(self.p.recovery_status()["next_retry_seconds"], 0)
                self.now += 61
                self.assertTrue(self.p.available)
            self.assertEqual(sdk.await_count, 4)
        with patch.object(self.p, "_sdk_chat", AsyncMock(return_value=response())):
            self.assertEqual(self.p._chat("planner", {}, system="JSON"), {"candidates": []})
        self.assertEqual(self.p.recovery_status()["provider_failures"], 0)
        self.assertFalse(self.p._provider_rejected_configuration)

    def test_schema_failure_cannot_consume_independent_review(self):
        with patch.object(self.p, "_sdk_chat", AsyncMock(return_value=response("{broken"))) as sdk:
            self.assertIsNone(self.p._chat("planner", {}, system="JSON"))
            self.assertEqual(sdk.await_count, 3)
        self.assertEqual(self.p._call_block_reason("planner"), "role_cooldown")
        self.assertTrue(self.p._can_call("review"))
        review = {"summary": "Observed evidence only", "evidence_claims": []}
        with patch.object(self.p, "_sdk_chat", AsyncMock(return_value=response(json.dumps(review)))):
            self.assertEqual(self.p._chat("review", {}, system="JSON"), review)
        self.assertEqual(self.p._call_block_reason("planner"), "role_cooldown")
        self.now += 31
        self.assertTrue(self.p.available)

    def test_retry_after_longer_than_client_cap_is_not_shortened(self):
        with patch.object(self.p, "_sdk_chat", AsyncMock(side_effect=HTTPFailure(429, {"retry-after": "120"}))) as sdk:
            self.assertIsNone(self.p._chat("planner", {}, system="JSON"))
            self.assertEqual(self.p.recovery_status()["next_retry_seconds"], 120.)
            self.now += 119
            self.assertIsNone(self.p._chat("planner", {}, system="JSON"))
            self.assertEqual(sdk.await_count, 1)
        self.now += 1
        self.assertTrue(self.p.available)

    def test_recovery_cannot_overrun_absolute_deadline(self):
        self.p.deadline = 110.
        with patch.object(self.p, "_sdk_chat", AsyncMock(side_effect=HTTPFailure(503, {"retry-after": "120"}))):
            self.assertIsNone(self.p._chat("planner", {}, system="JSON"))
        self.now += 120
        self.assertEqual(self.p._call_block_reason("planner"), "deadline")
        self.assertFalse(self.p._can_call("review"))

    def test_authentication_is_terminal_but_request_error_is_role_local(self):
        with patch.object(self.p, "_sdk_chat", AsyncMock(side_effect=HTTPFailure(400))):
            self.assertIsNone(self.p._chat("planner", {}, system="JSON"))
        self.assertTrue(self.p._can_call("review"))
        self.assertFalse(self.p._provider_rejected_configuration)
        with patch.object(self.p, "_sdk_chat", AsyncMock(side_effect=HTTPFailure(401))):
            self.assertIsNone(self.p._chat("review", {}, system="JSON"))
        self.assertTrue(self.p._provider_rejected_configuration)
        self.now += 300
        self.assertFalse(self.p.available)

    def test_time_defaults_have_no_reachable_call_or_token_quota(self):
        self.assertEqual((self.p.max_calls, self.p.max_tokens), (sys.maxsize, sys.maxsize))
        self.assertEqual(self.p.api_limit_source, "deadline_only")
        self.p.calls = 1001
        self.p.budget_tokens = 16_000_001
        self.assertTrue(self.p.available)
        with patch.dict(os.environ, {"FRANKEN_LLM_MAX_CALLS": "0"}):
            capped = llm.Planner(self.p.task, Path(self.directory.name) / "explicit", 1000.)
            self.assertEqual(capped._call_block_reason("planner"), "call_cap")

    def test_retry_after_parsing_and_typed_failure_classification(self):
        self.assertEqual(retry_after_seconds({"retry-after-ms": "1500"}), 1.5)
        self.assertEqual(retry_after_seconds({"retry-after": "Thu, 01 Jan 1970 00:02:00 GMT"}, wall_time=100), 20)
        self.assertIsNone(retry_after_seconds({"retry-after": "NaN"}))
        self.assertEqual(classify_failure(HTTPFailure(429, code="insufficient_quota")).kind, "permanent")
        self.assertEqual(classify_failure(ValueError(), response_received=True).kind, "schema")
        self.assertEqual(classify_failure(TimeoutError()).kind, "transient")
        self.assertEqual(classify_failure(RuntimeError(), response_received=True).kind, "internal")

    def test_client_processing_bug_is_not_retried_as_provider_failure(self):
        with patch.object(self.p, "_sdk_chat", AsyncMock(return_value=response())) as sdk, \
                patch.object(llm, "response_parts", side_effect=RuntimeError("synthetic processing bug")):
            self.assertIsNone(self.p._chat("planner", {}, system="JSON"))
            self.assertEqual(sdk.await_count, 1)
        self.assertEqual(self.p._last_call_failures[-1]["category"], "client_processing")
        self.assertTrue(self.p._can_call("review"))

    def test_transient_proposal_receipt_allows_recovery_on_same_evidence(self):
        with patch.object(self.p, "_compact_payload", return_value={"observed_facts": []}), \
                patch.object(self.p, "_sdk_chat", AsyncMock(side_effect=TimeoutError("synthetic"))):
            self.assertEqual(self.p.propose({}, [], [], 60, evidence_key="3:0"), [])
        self.assertFalse(self.p.planning_attempt_status()["retry_allowed"])
        self.now += 61
        self.assertTrue(self.p.planning_attempt_status()["retry_allowed"])
        with patch.object(self.p, "_compact_payload", return_value={"observed_facts": []}), \
                patch.object(self.p, "_sdk_chat", AsyncMock(return_value=response())):
            self.assertEqual(self.p.propose({}, [], [], 60, evidence_key="3:0"), [])
        self.assertEqual(self.p.calls, 2)
        self.assertEqual(self.p.planning_attempt_status()["status"], "empty")

    def test_repeated_transport_failures_do_not_exhaust_same_evidence(self):
        candidate = {"family": "extra_trees", "params": {"n_estimators": 400}, "features": {},
                     "target_transform": "none", "class_weight_power": 0., "hypothesis": "Measure the baseline"}
        sequence = [TimeoutError("synthetic")] * 4 + [response(json.dumps({"candidates": [candidate]}))]
        with patch.object(self.p, "_compact_payload", return_value={"observed_facts": []}), \
                patch.object(self.p, "_sdk_chat", AsyncMock(side_effect=sequence)) as sdk:
            for _ in range(4):
                self.assertEqual(self.p.propose({}, [], [], 60., evidence_key="same"), [])
                self.assertEqual(self.p.planning_attempt_status()["attempts_for_evidence"], 0)
                self.assertEqual(self.p.propose({}, [], [], 60., evidence_key="same"), [])
                self.now += 61
                self.assertTrue(self.p.planning_attempt_status()["retry_allowed"])
            result = self.p.propose({}, [], [], 60., evidence_key="same")
        self.assertEqual(sdk.await_count, 5)
        self.assertEqual(len(result), 1)
        self.assertEqual(self.p.planning_attempt_status()["attempts_for_evidence"], 1)

    def test_batch_proposals_preserve_parent_and_record_actual_diff(self):
        recipe = {"family": "extra_trees", "params": {"n_estimators": 400, "min_samples_leaf": 1,
            "max_features": 1.0}, "features": {"pairwise": []}, "target_transform": "none", "class_weight_power": 0.}
        parent = {"trial_id": "t021", "status": "ok", "candidate": recipe}
        candidates = [{"parent_id": "t021", "overrides": {"params": {"n_estimators": n}}, "hypothesis": "Measure tree count"}
                      for n in (450, 500, 550, 600)]
        with patch.object(self.p, "_compact_payload", return_value={"observed_facts": []}), \
                patch.object(self.p, "_sdk_chat", AsyncMock(return_value=response(json.dumps({"candidates": candidates})))):
            result = self.p.propose({}, [parent], [parent], 60, context={"max_new_candidates": 4})
        self.assertEqual(len(result), 4)
        for item in result:
            self.assertEqual(item["params"]["min_samples_leaf"], 1)
            self.assertEqual(item["params"]["max_features"], 1.0)
            self.assertEqual([row["path"] for row in item["proposal_parent_diff"]["changes"]], ["params.n_estimators"])

    def test_decision_context_preserves_engine_anchor_and_declared_splits(self):
        import frankenml_decisions
        with patch.object(frankenml_decisions, "build_decision_state", wraps=frankenml_decisions.build_decision_state) as build:
            payload = self.p._compact_payload({}, [], [], 60., {
                "anchor_trial_id": "t003", "admission_split_hashes": ["split-a", "split-b"],
                "max_new_candidates": 4})
        self.assertEqual(build.call_args.kwargs["anchor_trial_id"], "t003")
        self.assertEqual(build.call_args.kwargs["admission_split_hashes"], ["split-a", "split-b"])
        self.assertEqual(payload["budget"]["anchor_trial_id"], "t003")
        self.assertEqual(payload["budget"]["max_new_candidates"], 4)

    def test_runtime_family_availability_is_visible_to_planner(self):
        availability = {"tabm": {"available": False, "reason": "optional dependency unavailable"}}
        payload = self.p._compact_payload({"runtime_family_availability": availability}, [], [], 60., {})
        self.assertEqual(payload["profile"]["runtime_family_availability"], availability)
        self.assertIn("optional CPU neural tabular training tool", self.p._system())

    def test_tabm_training_cleaning_survives_planner_admission(self):
        recipe = {"family": "tabm", "params": {"numeric_transform": "standard"}, "features": {},
                  "target_transform": "none", "class_weight_power": 0., "parent_id": None,
                  "cleaning": {"method": "mad", "action": "downweight"}, "hypothesis": "Measure a weighted neural fit"}
        with patch.object(self.p, "_compact_payload", return_value={"observed_facts": []}), \
                patch.object(self.p, "_sdk_chat", AsyncMock(return_value=response(json.dumps({"candidates": [recipe]})))):
            result = self.p.propose({}, [], [], 60.)
        self.assertEqual(len(result), 1)
        self.assertEqual(result[0]["cleaning"]["method"], "mad")
        self.assertEqual(result[0]["params"]["numeric_transform"], "standard")


class RecipeTests(unittest.TestCase):
    def setUp(self):
        self.recipe = {"family": "extra_trees", "params": {"n_estimators": 400, "min_samples_leaf": 1,
            "max_features": 1.0}, "features": {"pairwise": [{"left": "a", "right": "b", "op": "product"}]},
            "target_transform": "none", "class_weight_power": 0.}
        self.parent = {"trial_id": "t021", "status": "ok", "candidate": copy.deepcopy(self.recipe)}

    def test_real_sgemm_partial_parent_reset_is_rejected(self):
        proposal = {**self.recipe, "parent_id": "t021", "params": {}, "features": {"pairwise": []}}
        with self.assertRaisesRegex(ValueError, "parent_id requires overrides"):
            resolve_recipe_override(proposal, [self.parent])

    def test_pairwise_removal_preserves_all_parent_model_parameters(self):
        result = resolve_recipe_override({"parent_id": "t021", "overrides": {"features": {"pairwise": []}}}, [self.parent])
        self.assertEqual(result["params"], self.recipe["params"])
        self.assertEqual(result["features"]["pairwise"], [])
        self.assertEqual(self.parent["candidate"], self.recipe)

    def test_wrong_typed_or_unknown_patch_cannot_default_silently(self):
        for overrides in ({"params": None}, {"features": None}, {"params": {"typo_trees": 600}},
                          {"features": {"unsupported_feature": True}}, {"class_weight_power": "0.5"},
                          {"features": {"missing_count": "false"}}, {"features": {"frequency": {"enabled": False}}},
                          {"params": {"bootstrap": "false"}}, {"params": {"n_estimators": "400"}},
                          {"params": {"max_features": [1.0]}}):
            with self.subTest(overrides=overrides), self.assertRaises(ValueError):
                resolve_recipe_override({"parent_id": "t021", "overrides": overrides}, [self.parent])

    def test_standalone_requires_explicit_complete_shape(self):
        for proposal in ({"family": "extra_trees"}, {**self.recipe, "params": None}):
            with self.assertRaises(ValueError):
                resolve_recipe_override(proposal, [])
        self.assertEqual(resolve_recipe_override({**self.recipe, "parent_id": None}, []), {**self.recipe, "parent_id": None})

    def test_exact_code_preserved_and_explicit_deletion_still_atomic(self):
        self.parent["candidate"].update(feature_code="def transform(X):\n    return X.copy()", feature_request="original formula")
        result = resolve_recipe_override({"parent_id": "t021", "overrides": {"params": {"n_estimators": 600}}}, [self.parent])
        self.assertEqual(result["feature_code"], self.parent["candidate"]["feature_code"])
        deleted = resolve_recipe_override({"parent_id": "t021", "overrides": {"feature_code": {"$delete": True}}}, [self.parent])
        self.assertNotIn("feature_code", deleted)
        self.assertNotIn("feature_request", deleted)
        with self.assertRaises(ValueError):
            resolve_recipe_override({"parent_id": "t021", "overrides": {"feature_code": {"$delete": True}, "feature_request": "replacement"}}, [self.parent])

    def test_registered_tabm_parameters_are_available_without_torch_import(self):
        from frankenml_search import PARAMS
        # Registration may be extended independently of this dependency-free
        # planner; no model constructor or optional torch import is necessary.
        with patch.dict(PARAMS, {"tabm": {"k", "numeric_transform", "learning_rate"}}):
            candidate = {"family": "tabm", "params": {"k": 16, "numeric_transform": "quantile", "learning_rate": .002},
                         "features": {}, "target_transform": "none", "class_weight_power": 0.}
            self.assertEqual(resolve_recipe_override(candidate, []), candidate)
            for value in (True, "unknown", None):
                invalid = {**candidate, "params": {"numeric_transform": value}}
                with self.assertRaises(ValueError):
                    resolve_recipe_override(invalid, [])


if __name__ == "__main__":
    unittest.main()
