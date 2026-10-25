"""Executable planning grammar and normalization trace; no API or estimator fits."""
from pathlib import Path
import copy
import hashlib
import json
import os
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from frankenml_context import RECIPE_KEYS, bound_payload, compact_search_state, resolve_recipe_override
from frankenml_llm import (Planner, _output_contract, proposal_normalization_receipt,
                           sanitize_candidate, validate_planner_envelope)
from frankenml_llm_vocabulary import experiment_vocabulary, planner_response_examples
from frankenml_research import make_observed_facts
from frankenml_search import PARAMS, sanitize
from frankenml_skills import validate_research_action


def records():
    result = []
    for name, family in (("observed_trial", "lightgbm"), ("observed_baseline", "catboost"),
                         ("observed_code_trial", "lightgbm")):
        candidate = sanitize({"family": family, "params": {}, "features": {},
            "target_transform": "none", "class_weight_power": 0., "origin": "builtin"})
        if name == "observed_code_trial":
            candidate["feature_code"] = "def transform(X):\n    return X.copy()\n"
        result.append({"trial_id": name, "candidate": candidate, "origin": "builtin",
            "status": "ok", "score": .5, "utility": -.5, "purpose": "primary_search",
            "worker_started": True, "training_started": True, "training_completed": True,
            "best_iteration": 20, "elapsed_seconds": 1., "split_hash": "synthetic-primary",
            "execution": {"status": "ok", "returncode": 0}})
    return result


class PlannerContractTests(unittest.TestCase):
    def setUp(self):
        env = patch.dict(os.environ, {"FRANKEN_LLM_TOOLKIT": "1", "OPENAI_API_KEY": "synthetic",
            "OPENAI_MODEL": "synthetic", "OPENAI_BASE_URL": "https://example.invalid/v1"}, clear=True)
        env.start(); self.addCleanup(env.stop)

    def test_every_documented_supervised_response_passes_actual_validators(self):
        for task_type in ("classification", "regression"):
            history = records()
            before = copy.deepcopy(history)
            for label, envelope in planner_response_examples(task_type).items():
                with self.subTest(task_type=task_type, label=label):
                    candidates, actions = validate_planner_envelope(json.loads(json.dumps(envelope)))
                    for candidate in candidates:
                        resolved = resolve_recipe_override(candidate, history)
                        self.assertIsNotNone(sanitize_candidate(resolved))
                    for action in actions:
                        accepted = validate_research_action(action, history, task_type=task_type)
                        self.assertEqual(accepted["tool"], action["tool"])
            self.assertEqual(history, before)

    def test_prompt_uses_exact_child_and_member_shapes_without_null_defaults(self):
        examples = planner_response_examples("regression")
        child = examples["child"]["candidates"][0]
        self.assertEqual(set(child), {"parent_id", "overrides", "hypothesis", "evidence_claims"})
        self.assertNotIn("cleaning", examples["standalone"]["candidates"][0])
        for name in ("inspect_ensemble", "propose_blend", "propose_oof_blend", "propose_stack"):
            action = examples[name]["research_actions"][0]
            self.assertIn("member_ids", action)
            self.assertFalse({"trial_id", "trial_ids", "baseline_trial_id"} & set(action))
        contract = _output_contract("planner", task_type="regression")
        self.assertIn(json.dumps(examples, ensure_ascii=False, separators=(",", ":")), contract)
        self.assertNotIn('"cleaning":null', contract)
        vocabulary = experiment_vocabulary()
        self.assertNotIn("trial_id?", vocabulary["research_tools"]["response"])

    def test_original_ambiguous_v30_shapes_remain_rejected(self):
        child = planner_response_examples("regression")["child"]["candidates"][0]
        for extra in ({"cleaning": None}, {"params": {}}, {"class_weight_power": 0.}):
            with self.subTest(extra=extra), self.assertRaisesRegex(ValueError, "inside overrides"):
                resolve_recipe_override({**child, **extra}, records())
        with self.assertRaisesRegex(ValueError, "cannot change family"):
            resolve_recipe_override({**child, "family": "xgboost"}, records())
        action = planner_response_examples("regression")["inspect_ensemble"]["research_actions"][0]
        for extra in ({"trial_id": "observed_trial"}, {"trial_ids": action["member_ids"]}):
            with self.subTest(extra=extra), self.assertRaises(ValueError):
                validate_research_action({**action, **extra}, records(), task_type="regression")

    def test_malformed_envelopes_are_explicit_errors_not_empty_successes(self):
        bad = (None, [], {}, {"candidates": None}, {"research_actions": {}},
               {"candidates": [None]}, {"research_actions": [None]}, {"analysis": "skip"},
               {"research_actions": [{}, {}]}, {"candidates": [{}], "research_actions": [{}]})
        for value in bad:
            with self.subTest(value=value), self.assertRaises(ValueError):
                validate_planner_envelope(value)
        self.assertEqual(validate_planner_envelope({"candidates": []}), ([], []))
        self.assertEqual(validate_planner_envelope({"candidates": [], "research_actions": []}), ([], []))

    def test_parser_delivers_actionable_feedback_for_malformed_envelope(self):
        with tempfile.TemporaryDirectory() as directory:
            planner = Planner({"task_type": "regression", "metric": "rmse"}, Path(directory),
                              time.monotonic()+60, enabled=True, loop="adaptive")
            with patch.object(planner, "_chat", return_value={"research_actions": {"tool": "inspect_trial"}}):
                self.assertEqual(planner.propose({}, records(), records()[:1], 30), [])
            self.assertEqual(planner.candidate_rejections_by_reason["planner_response_schema"], 1)
            self.assertIn("JSON arrays", planner._recent_proposal_rejections[-1]["error"])

    def test_task_filter_preserves_every_executable_parameter_of_visible_families(self):
        full = experiment_vocabulary()
        for task_type in ("classification", "regression", "ranking", "clustering", "anomaly_detection"):
            current = experiment_vocabulary(task_type)["model_parameters"]
            for family, fields in current["by_family"].items():
                self.assertEqual(fields, sorted(PARAMS[family]))
                self.assertTrue(set(fields) <= set(current["types_and_limits"]))
            self.assertLessEqual(len(current["types_and_limits"]), len(full["model_parameters"]["types_and_limits"]))
        regression = experiment_vocabulary("regression")["model_parameters"]["by_family"]
        self.assertIn("tabm", regression)
        self.assertIn("text_linear", regression)
        self.assertNotIn("gaussian_nb", regression)
        self.assertNotIn("kmeans", regression)

    def test_noop_cleaning_has_bound_recomputable_provenance(self):
        raw = planner_response_examples("regression")["standalone"]["candidates"][0]
        raw.update(family="tabm", cleaning=None)
        resolved = resolve_recipe_override(raw, records())
        accepted = sanitize_candidate(resolved)
        receipt = proposal_normalization_receipt(raw, resolved, accepted, proposal_index=2,
                    request={"call": 7, "request_sha256": "a"*64})
        self.assertNotIn("cleaning", accepted)
        self.assertEqual(receipt["documented_normalizations"], [{"path": "cleaning",
            "rule": "cleaning_disabled_omitted", "source_value": None, "destination": "absent"}])
        digest = lambda x: hashlib.sha256(json.dumps(x, ensure_ascii=False, sort_keys=True,
            separators=(",", ":"), allow_nan=False).encode()).hexdigest()
        self.assertEqual(receipt["raw_proposal_sha256"], digest(raw))
        self.assertEqual(receipt["normalized_recipe_sha256"], digest({k: v for k, v in accepted.items() if k in RECIPE_KEYS}))
        self.assertEqual((receipt["call"], receipt["proposal_index"]), (7, 2))
        changed = {**raw, "params": {"k": 16}}
        other = proposal_normalization_receipt(changed, resolve_recipe_override(changed, records()),
            sanitize_candidate(changed), proposal_index=2)
        self.assertNotEqual(other["raw_proposal_sha256"], receipt["raw_proposal_sha256"])
        self.assertNotEqual(other["normalized_recipe_sha256"], receipt["normalized_recipe_sha256"])

    def test_child_cleaning_removal_does_not_erase_parent_cleaning_identity(self):
        history = records()
        history[0]["candidate"]["cleaning"] = {"method": "mad", "action": "downweight"}
        raw = {"parent_id": "observed_trial", "overrides": {"cleaning": None},
               "hypothesis": "Ablate cleaning", "evidence_claims": []}
        resolved = resolve_recipe_override(raw, history)
        receipt = proposal_normalization_receipt(raw, resolved, sanitize_candidate(resolved), proposal_index=0)
        self.assertEqual(receipt["raw_parent_id"], "observed_trial")
        self.assertEqual(history[0]["candidate"]["cleaning"]["method"], "mad")
        self.assertEqual(receipt["documented_normalizations"][0]["source_value"], None)

    def test_real_parser_logs_exact_normalization_receipt(self):
        with tempfile.TemporaryDirectory() as directory:
            planner = Planner({"task_type": "regression", "metric": "rmse"}, Path(directory),
                              time.monotonic()+60, enabled=True, loop="adaptive")
            raw = planner_response_examples("regression")["standalone"]["candidates"][0]
            raw.update(family="tabm", cleaning=None)
            with patch.object(planner, "_chat", return_value={"candidates": [raw]}):
                accepted = planner.propose({}, records(), records()[:1], 30)
            self.assertEqual(len(accepted), 1)
            receipt = accepted[0]["proposal_provenance"]
            rows = [json.loads(line) for line in (Path(directory)/"llm_events.jsonl").read_text().splitlines()]
            self.assertEqual(next(r["provenance"] for r in rows if r["event"] == "proposal_normalized"), receipt)
            self.assertEqual(receipt["documented_normalizations"][0]["rule"], "cleaning_disabled_omitted")

    def test_search_state_survives_packing_without_becoming_measured_fact(self):
        state = {"phase": "explore", "frontier": [{"trial_id": "observed_trial", "state": "deferred",
                 "expected_primary_seconds": 9., "expected_admission_seconds": 40.}],
                 "search_seconds_remaining": 120.}
        with tempfile.TemporaryDirectory() as directory:
            planner = Planner({"task_type": "regression", "metric": "rmse"}, Path(directory),
                              time.monotonic()+60, enabled=True, loop="adaptive")
            payload = planner._compact_payload({}, records(), records()[:1], 30, {"search_state": state})
        self.assertEqual(payload["search_state"], state)
        packed = bound_payload(payload, 8000, make_observed_facts)
        self.assertEqual(packed["search_state"], state)
        self.assertFalse(any("search_state" in row["fact_id"] for row in packed["observed_facts"]))
        huge = {**state, "frontier": state["frontier"]*100, "debug": "x"*10000}
        compact = compact_search_state(huge)
        self.assertLess(len(json.dumps(compact)), 4500)
        self.assertTrue(compact["details_omitted"])
        self.assertGreater(compact["frontier_omitted_count"], 0)


if __name__ == "__main__":
    unittest.main()
