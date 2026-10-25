"""Offline component contracts; synthetic metadata and mocked wire, no fits/API."""
import copy
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

SOURCE = Path(os.environ.get("FRANKEN_TEST_COMPONENT_SRC", Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(SOURCE))
import frankenml_llm as llm
import frankenml_context as context
from frankenml_research import make_observed_facts, validate_evidence_claims


def wire_response(value):
    return {"model": "mimo-v2.6-flash", "choices": [{"message": {"content": json.dumps(value)},
        "finish_reason": "stop"}], "usage": {"prompt_tokens": 100, "completion_tokens": 100}}


class LLMComponentTests(unittest.TestCase):
    def setUp(self):
        environment = patch.dict(os.environ, {"OPENAI_API_KEY": "synthetic-component-key",
            "OPENAI_MODEL": "mimo-v2.6-flash", "OPENAI_BASE_URL": "https://synthetic.invalid/v1"}, clear=True)
        environment.start(); self.addCleanup(environment.stop)
        temporary = tempfile.TemporaryDirectory(); self.addCleanup(temporary.cleanup)
        self.work = Path(temporary.name)
        self.planner = llm.Planner({"task_type": "classification", "metric": "macro_f1",
            "research_contract": "verified_evidence_v1"}, self.work, time.monotonic() + 600, loop="adaptive")
        self.recipe = {"family": "lightgbm", "params": {"num_leaves": 31}, "features": {},
            "target_transform": "none", "class_weight_power": 0., "origin": "builtin"}
        self.record = {"trial_id": "t0", "status": "ok", "score": .61, "utility": .61,
            "candidate": self.recipe, "split_hash": "synthetic_split", "training_started": True,
            "training_completed": True, "elapsed_seconds": 10.}
        self.profile = {"columns": ["x"], "dtypes": {"x": "float64"}, "n_rows": 100, "n_features": 1}

    def test_tool_citation_rejection_is_actionable_in_next_actual_wire_then_corrected(self):
        requests = []
        async def exchange(body, timeout):
            payload = json.loads(body["messages"][-1]["content"])
            requests.append(payload)
            value = next(row["value"] for row in payload["observed_facts"] if row["fact_id"] == "t0:score")
            return wire_response({"research_actions": [{"tool": "inspect_trial", "trial_id": "t0",
                "evidence_claims": [{"fact_id": "t0:score", "value": value + (1 if len(requests) == 1 else 0)}]}]})
        with patch.object(self.planner, "_sdk_chat", exchange):
            self.assertEqual(self.planner.propose(self.profile, [self.record], [self.record], 500), [])
            self.assertEqual(self.planner.pending_research_actions, [])
            self.assertEqual(self.planner.propose(self.profile, [self.record], [self.record], 490), [])
        self.assertEqual(len(requests), 2)
        rejection = requests[1]["recent_proposal_rejections"][-1]
        detail = rejection["citation_feedback"]
        self.assertEqual(detail["issues"], [{"reason": "numeric_mismatch", "claim_index": 0,
            "fact_id": "t0:score", "previous_request_value": .61, "claimed_value": .61 + 1}])
        self.assertEqual(detail["observed_facts_sha256"], llm.request_evidence_summary(requests[0])["observed_facts_sha256"])
        self.assertEqual(rejection["proposal_call"], 1)
        self.assertEqual(rejection["intent"]["source"], "requested_tool_action")
        self.assertTrue(any(row.get("requested") == "inspect_trial" for row in rejection["intent"]["changes"]))
        self.assertEqual(len(self.planner.pending_research_actions), 1)
        self.assertTrue(self.planner.pending_research_actions[0]["evidence_audit"]["passed"])
        events = self.work.joinpath("llm_events.jsonl").read_text()
        self.assertNotIn("synthetic-component-key", events)

    def test_candidate_bad_claim_stays_rejected_with_precise_feedback(self):
        response = {"candidates": [{"parent_id": "t0", "overrides": {"params": {"num_leaves": 15}},
            "evidence_claims": [{"fact_id": "t0:score", "value": "0.61"}]}]}
        async def exchange(body, timeout): return wire_response(response)
        with patch.object(self.planner, "_sdk_chat", exchange):
            self.assertEqual(self.planner.propose(self.profile, [self.record], [self.record], 500), [])
        rejection = self.planner._recent_proposal_rejections[-1]
        self.assertEqual(rejection["reason"], "ungrounded_evidence")
        issue = rejection["citation_feedback"]["issues"][0]
        self.assertEqual(issue["reason"], "value_or_type_mismatch")
        self.assertIsInstance(issue["previous_request_value"], float)
        self.assertIsInstance(issue["claimed_value"], str)

    def test_unknown_fact_is_not_recovered_from_hidden_history(self):
        facts = [{"fact_id": "visible:score", "value": .5}]
        claim = {"evidence_claims": [{"fact_id": "hidden:score", "value": .99}]}
        audit = validate_evidence_claims(claim, facts)
        detail = llm.citation_rejection_feedback(audit, facts)
        self.assertEqual(detail["issues"], [{"reason": "unknown_fact", "claim_index": 0, "fact_id": "hidden:score"}])
        self.assertFalse(audit["passed"])
        self.assertEqual(make_observed_facts({"recent_proposal_rejections": [{"citation_feedback": detail}]}), [])

    def test_missing_claim_and_many_errors_remain_explicit_bounded_feedback(self):
        facts = [{"fact_id": "t0:score", "value": .61}]
        missing = llm.citation_rejection_feedback(validate_evidence_claims({}, facts), facts)
        self.assertEqual(missing["issues"], [{"reason": "missing_evidence_claims"}])
        claim = {"evidence_claims": [{"fact_id": "absent" + str(i), "value": i} for i in range(20)]}
        detail = llm.citation_rejection_feedback(validate_evidence_claims(claim, facts), facts)
        self.assertEqual(len(detail["issues"]), 3)
        self.assertEqual(detail["omitted_issues"], 17)
        json.dumps(detail, allow_nan=False)

    def test_malformed_boolean_nonfinite_and_duplicate_claims_do_not_gain_acceptance(self):
        facts = [{"fact_id": "t0:score", "value": 1.}]
        cases = [([{"fact_id": "t0:score", "value": True}], "value_or_type_mismatch"),
            ([{"fact_id": "t0:score", "value": float("nan")}], "nonfinite_or_nonscalar_claim"),
            ([{"fact_id": "t0:score", "value": [1]}], "nonfinite_or_nonscalar_claim"),
            ([{"fact_id": "t0:score"}], "malformed_claim"),
            ([{"fact_id": "t0:score", "value": 1}, {"fact_id": "t0:score", "value": 1}], "duplicate_claim")]
        for claims, reason in cases:
            with self.subTest(reason=reason):
                audit = validate_evidence_claims({"evidence_claims": claims}, facts)
                detail = llm.citation_rejection_feedback(audit, facts)
                self.assertFalse(audit["passed"])
                self.assertEqual(detail["issues"][0]["reason"], reason)
                json.dumps(detail, allow_nan=False)

    def test_long_citation_values_are_explicitly_omitted_not_rewritten(self):
        original = "measured status " * 1000
        facts = [{"fact_id": "t0:status", "value": original}]
        audit = validate_evidence_claims({"evidence_claims": [{"fact_id": "t0:status", "value": "ok"}]}, facts)
        detail = llm.citation_rejection_feedback(audit, facts)
        issue = detail["issues"][0]
        self.assertNotIn("previous_request_value", issue)
        self.assertEqual(issue["previous_request_value_omitted"]["sha256"], hashlib.sha256(original.encode()).hexdigest())
        self.assertLess(len(json.dumps(detail)), 1500)
        self.assertEqual(facts[0]["value"], original)

    def test_context_pressure_keeps_latest_error_and_first_citation_cause(self):
        self.planner._last_successful_request = {"call": 2, "request_sha256": "a" * 64}
        facts = [{"fact_id": "t0:score", "value": .61}]
        claim = {"evidence_claims": [{"fact_id": "missing", "value": 2}, {"fact_id": "t0:score", "value": 3}]}
        detail = llm.citation_rejection_feedback(validate_evidence_claims(claim, facts), facts)
        self.planner._reject_proposal("ungrounded_evidence", "Candidate citations were rejected", claim,
                                     citation_feedback=detail)
        payload = {"profile": {"dictionary": "x" * 10000},
            "recent_proposal_rejections": copy.deepcopy(self.planner._recent_proposal_rejections)}
        context.bound_rejection_feedback(payload, 2000)
        kept = payload["recent_proposal_rejections"][-1]
        self.assertEqual(kept["error"], "Candidate citations were rejected")
        self.assertEqual(kept["citation_feedback"]["issues"][0]["reason"], "unknown_fact")
        self.assertEqual(kept["citation_feedback"]["omitted_issues"], 1)
        self.assertEqual(len(detail["issues"]), 2)

    def test_context_pressure_keeps_specific_schema_error(self):
        self.planner._reject_proposal("unknown_feature_column", "Unknown column: raw_sensor_x", self.recipe)
        payload = {"padding": "x" * 10000,
            "recent_proposal_rejections": copy.deepcopy(self.planner._recent_proposal_rejections)}
        context.bound_rejection_feedback(payload, 2000)
        self.assertEqual(payload["recent_proposal_rejections"][-1]["error"], "Unknown column: raw_sensor_x")

    def test_repair_final_admission_counts_actual_compact_wire_not_pretty_whitespace(self):
        # A large exact column list is legal input context; it is not truncated
        # to make a complete-candidate repair appear to fit.
        policy = llm.ContextBudget(explicit_char_cap=8000)
        candidate = {**self.recipe, "features": {"drop_columns": ["x" + str(i) for i in range(950)]}}
        raw = {"candidate": candidate, "request": "Repair exact supplied candidate", "profile": {}}
        with patch.object(llm.ContextBudget, "from_env", return_value=policy), patch.object(self.planner, "_system", return_value="JSON"):
            packed = self.planner._compact_role_payload(raw, "repair")
        self.assertIsNotNone(packed)
        actual = json.dumps(packed, ensure_ascii=False, default=str, separators=(",", ":"))
        self.assertLessEqual(len(actual), 8000)
        self.assertGreater(len(json.dumps(packed, ensure_ascii=False, default=str)), 8000)
        self.assertEqual(packed["candidate"], candidate)
        self.assertTrue(policy.assess("JSON", actual, packing=True)["fits"])

    def test_overcap_exact_repair_still_declines_without_altering_recipe(self):
        policy = llm.ContextBudget(explicit_char_cap=8000)
        candidate = {**self.recipe, "features": {"drop_columns": ["x" + str(i) for i in range(2000)]}}
        before = copy.deepcopy(candidate)
        with patch.object(llm.ContextBudget, "from_env", return_value=policy), patch.object(self.planner, "_system", return_value="JSON"):
            packed = self.planner._compact_role_payload({"candidate": candidate, "request": "Repair", "profile": {}}, "repair")
        self.assertIsNone(packed)
        self.assertEqual(candidate, before)
        self.assertEqual(self.planner.calls, 0)

    def test_oversized_rejected_code_declines_repair_without_second_http_call(self):
        candidate = {**self.recipe, "feature_request": "Add a row-wise transformation"}
        original = copy.deepcopy(candidate)
        invalid_code = "import os\n" + "#" + "x" * 9000
        async def exchange(body, timeout): return wire_response({"feature_code": invalid_code})
        with patch.dict(os.environ, {"FRANKEN_LLM_CONTEXT_CHARS": "8000"}), \
                patch.object(self.planner, "_sdk_chat", side_effect=exchange) as sdk:
            result = self.planner.code_features(candidate, self.profile, 60.)
        self.assertEqual(sdk.call_count, 1)
        self.assertNotIn("feature_code", result)
        self.assertEqual(result["generation_failure"]["category"], "context_budget")
        self.assertEqual(result["generation_failure"]["stage"], "feature_code_repair")
        self.assertFalse(result["generation_failure"]["quality_measured"])
        self.assertEqual(candidate, original)
        self.assertEqual(self.planner._last_call_stop_reason, "context_packing")

    def test_public_repair_overflow_is_local_none_without_http(self):
        candidate = {**self.recipe, "feature_code": "def transform(X):\n    #" + "x" * 12000 + "\n    return X\n"}
        before = copy.deepcopy(candidate)
        with patch.dict(os.environ, {"FRANKEN_LLM_CONTEXT_CHARS": "8000"}), \
                patch.object(self.planner, "_sdk_chat", side_effect=AssertionError("unexpected HTTP")) as sdk:
            result = self.planner.repair(candidate, "Synthetic execution error", self.profile, 60.)
        self.assertIsNone(result)
        sdk.assert_not_called()
        self.assertEqual(candidate, before)
        self.assertEqual(self.planner._last_call_stop_reason, "context_packing")

    def test_impossible_review_declines_once_with_explicit_local_receipt(self):
        profile = {"columns": ["wide_feature_" + str(i) for i in range(1000)]}
        original = copy.deepcopy((profile, self.record))
        with patch.dict(os.environ, {"FRANKEN_LLM_CONTEXT_CHARS": "8000"}), \
                patch.object(self.planner, "_sdk_chat", side_effect=AssertionError("unexpected HTTP")) as sdk:
            result = self.planner.review(profile, [self.record], [self.record], 60.)
            repeated = self.planner.review(profile, [self.record], [self.record], 60.)
        self.assertEqual(result["status"], "unavailable_context_budget")
        self.assertFalse(result["api_called"])
        self.assertFalse(result["selection_changed"])
        self.assertEqual(result["failures"][0]["category"], "context_budget")
        self.assertTrue(self.planner.final_review_attempted)
        self.assertEqual(result, repeated)
        self.assertEqual((profile, self.record), original)
        sdk.assert_not_called()
        events = [json.loads(line) for line in self.work.joinpath("llm_events.jsonl").read_text().splitlines()]
        self.assertEqual(sum(row["event"] == "final_review" for row in events), 1)
        self.assertEqual(sum(row["event"] == "request" for row in events), 0)

    def test_only_typed_capacity_failure_is_converted_to_local_decline(self):
        with patch.object(self.planner, "_bound_context_payload", side_effect=ValueError("corrupt source evidence")):
            with self.assertRaisesRegex(ValueError, "corrupt source"):
                self.planner._compact_role_payload({"candidate": self.recipe, "request": "Repair"}, "repair")
        with patch.object(self.planner, "_compact_payload", side_effect=ValueError("corrupt source evidence")):
            with self.assertRaisesRegex(ValueError, "corrupt source"):
                self.planner.review(self.profile, [self.record], [self.record], 60.)
        self.assertFalse(self.planner.final_review_attempted)


if __name__ == "__main__":
    unittest.main()
