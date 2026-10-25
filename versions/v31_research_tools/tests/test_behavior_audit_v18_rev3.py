"""Independent saved-log auditing contracts: no production imports or ML/API."""
from __future__ import annotations

import copy
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch


SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "audit_v18_full_budget.py"
SPEC = importlib.util.spec_from_file_location("behavior_audit_v18_rev3", SCRIPT)
audit = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(audit)


def records():
    parent = {"trial_id": "parent", "status": "ok", "origin": "builtin", "score": .7,
              "candidate": {"family": "histgb", "params": {"max_features": 1.0},
                            "features": {"mode": "standard"}}}
    child = {"trial_id": "failed", "status": "failed", "origin": "llm", "score": None,
             "utility": None, "candidate": copy.deepcopy(parent["candidate"]),
             "failure": {"category": "worker_execution", "exception_type": "RuntimeError"},
             "error": "Traceback: private raw content\nexample.InvalidParameterError: got int 1; expected float.\n"}
    child["candidate"]["parent_id"] = "parent"
    child["effective_config"] = copy.deepcopy(child["candidate"])
    child["effective_config"]["params"]["max_features"] = 1
    child["effective_config"]["params"]["max_iter"] = 100
    return {"parent": parent, "failed": child}


def failure_block(indexed=None):
    indexed = indexed or records()
    source = indexed["failed"]
    requested = audit.measured_recipe({"candidate": source["candidate"]})
    effective = audit.measured_recipe(source)
    return {"trial_id": "failed", "status": "failed", "origin": "llm", "family": "histgb",
            "quality_measured": False, "failure": {"category": "worker_execution", "quality_measured": False},
            "exception_type": "example.InvalidParameterError", "error": "got int 1; expected float.\n",
            "error_sha256": hashlib.sha256(source["error"].encode()).hexdigest(),
            "requested_recipe_sha256": audit.recipe_digest(requested),
            "effective_recipe_sha256": audit.recipe_digest(effective),
            "candidate": requested, "recipe_complete": True, "recipe_basis": "requested_candidate",
            "requested_effective_diff": {"scope": "common_requested_effective_paths; added defaults excluded",
                "changes": [{"path": "params.max_features", "requested": 1.0, "effective": 1,
                             "requested_type": "float", "effective_type": "int"}],
                "changes_found": 1, "changes_omitted": 0, "scan_truncated": False},
            "parent_id": "parent", "successful_parent_id": "parent", "successful_parent_verified": True,
            "parent_recipe_sha256": audit.recipe_digest(audit.measured_recipe(indexed["parent"])),
            "parent_recovery": {"use_exact_parent_override": {"parent_id": "parent", "overrides": {}},
                                "scope": "Restores successful parent only; does not recreate the failed change."}}


def context(payload, call=1, purpose="planner"):
    return {"event": "request_context", "call": call, "purpose": purpose, "payload": payload,
            "payload_sha256": hashlib.sha256(json.dumps(payload, ensure_ascii=False, default=str).encode()).hexdigest()}


def review_fixture():
    payload = {"evidence": [{"trial_id": "latest"}],
        "parent_comparisons": [{"parent_id": "comparison_parent", "child_id": "comparison_child"}],
        "experiment_ledger": {"best_by_family": [{"trial_id": "family_best"}],
                              "failed_trials": [{"trial_id": "ledger_failure"}],
                              "adverse_parent_comparisons": [{"trial_id": "adverse_child", "parent_id": "adverse_parent"}]},
        "latest_execution_failure": {"trial_id": "failed", "successful_parent_id": "recovery_parent"},
        "research_results": [{"trial_id": "research_latest", "action": {"trial_id": "action_trial",
            "baseline_trial_id": "action_parent"}, "retrieved_trial_id": "retrieved",
            "baseline_trial_id": "baseline", "experiment": {"trial_id": "nested_trial"},
            "parent": {"trial_id": "nested_parent"}}],
        "review_requirements": {"reviewed_trial_ids": ["latest"], "reviewed_research_ids": ["research_latest"]},
        "observed_facts": [{"fact_id": "latest:score", "value": .7},
            {"fact_id": "comparison_child:parent_comparison.utility_delta", "value": -.02},
            {"fact_id": "research_latest:status", "value": "ok"}]}
    trial_ids = ["latest", "comparison_parent", "comparison_child", "family_best", "ledger_failure",
                 "adverse_child", "adverse_parent", "failed", "recovery_parent", "action_trial",
                 "action_parent", "retrieved", "baseline", "nested_trial", "nested_parent"]
    reply = {"status": "accepted", "analysis": {"reviewed_trial_ids": trial_ids,
             "reviewed_research_ids": ["research_latest"], "evidence_claims": copy.deepcopy(payload["observed_facts"])},
             "selection_changed": False}
    return payload, reply


class FailureProvenanceTests(unittest.TestCase):
    def audited(self, block=None, indexed=None, count=2):
        indexed = indexed or records()
        payload = {"latest_execution_failure": failure_block(indexed) if block is None else block,
                   "experiment_ledger": {"total_trials": count}}
        return audit.audit_failures([context(payload)], indexed)

    def test_exact_requested_recipe_retains_float_and_effective_int(self):
        result = self.audited()
        self.assertEqual(result["provenance_check"], "observed_pass")
        self.assertEqual(result["latest_failure_delivery_check"], "observed_pass")
        observation = result["observations"][0]
        self.assertEqual(observation["recipe_representation"], "exact_requested")
        self.assertNotEqual(observation["requested_recipe_sha256"], observation["effective_recipe_sha256"])
        self.assertEqual(observation["typed_changes_visible"][0]["requested_type"], "float")
        self.assertNotIn("private raw content", json.dumps(result))
        self.assertNotIn("got int 1", json.dumps(result))

    def test_explicit_missing_recipe_is_accepted_without_failed_parent_override(self):
        block = failure_block()
        block.update(candidate=None, recipe_complete=False,
                     recipe_missing={"reason": "context_budget", "trial_id": "failed",
                                     "sha256": block["requested_recipe_sha256"]})
        self.assertEqual(self.audited(block)["provenance_check"], "observed_pass")
        block["recipe_missing"]["use_exact_parent_override"] = {"parent_id": "failed", "overrides": {}}
        self.assertEqual(self.audited(block)["provenance_check"], "observed_violation")

    def test_missing_recipe_marker_or_wrong_digest_is_rejected(self):
        for patch_value in ({"candidate": None}, {"requested_recipe_sha256": "wrong"},
                            {"effective_recipe_sha256": "wrong"}, {"error_sha256": "wrong"}):
            with self.subTest(patch_value=patch_value):
                block = failure_block()
                block.update(patch_value)
                self.assertEqual(self.audited(block)["provenance_check"], "observed_violation")

    def test_equal_numeric_value_does_not_hide_changed_runtime_type(self):
        for location in ("candidate", "typed_diff_value", "typed_diff_type"):
            with self.subTest(location=location):
                block = failure_block()
                if location == "candidate":
                    block["candidate"]["params"]["max_features"] = 1
                elif location == "typed_diff_value":
                    block["requested_effective_diff"]["changes"][0]["requested"] = 1
                else:
                    block["requested_effective_diff"]["changes"][0]["requested_type"] = "int"
                self.assertEqual(self.audited(block)["provenance_check"], "observed_violation")

    def test_error_tail_category_and_quality_are_source_checked(self):
        for update in ({"error": "invented error"}, {"exception_type": "WrongError"},
                       {"quality_measured": True}, {"score": 0.0},
                       {"failure": {"category": "quality_worse", "quality_measured": False}}):
            with self.subTest(update=update):
                block = failure_block()
                block.update(update)
                self.assertEqual(self.audited(block)["provenance_check"], "observed_violation")

    def test_unverified_or_failed_parent_cannot_be_advertised_for_recovery(self):
        block = failure_block()
        block["parent_recovery"]["use_exact_parent_override"]["parent_id"] = "failed"
        self.assertFalse(self.audited(block)["observations"][0]["checks"]["successful_parent_provenance"])

    def test_stale_failure_after_new_failure_is_flagged(self):
        indexed = records()
        indexed["later_failure"] = {**copy.deepcopy(indexed["failed"]), "trial_id": "later_failure"}
        result = self.audited(failure_block(), indexed, count=3)
        self.assertEqual(result["latest_failure_delivery_check"], "observed_violation")
        self.assertFalse(result["observations"][0]["latest_in_declared_history"])

    def test_no_future_failure_is_required_from_prior_request(self):
        indexed = records()
        indexed["later_failure"] = {**copy.deepcopy(indexed["failed"]), "trial_id": "later_failure"}
        self.assertEqual(self.audited(failure_block(), indexed, count=2)["provenance_check"], "observed_pass")

    def test_rev2_without_block_is_not_a_false_live_pass_or_contract_failure(self):
        result = audit.audit_failures([context({"experiment_ledger": {"total_trials": 2}})], records())
        self.assertEqual(result["provenance_check"], "not_observed")
        self.assertEqual(result["latest_failure_delivery_check"], "not_observed")
        self.assertTrue(result["legacy_or_unused_instrumentation"])
        self.assertFalse(result["visibility_observations"][0]["matches_latest"])

    def test_missing_block_after_observed_instrumentation_is_flagged(self):
        contexts = [context({"experiment_ledger": {"total_trials": 2}, "latest_execution_failure": failure_block()}),
                    context({"experiment_ledger": {"total_trials": 2}}, call=2)]
        result = audit.audit_failures(contexts, records())
        self.assertEqual(result["latest_failure_delivery_check"], "observed_violation")

    def test_unknown_history_length_does_not_claim_chronology(self):
        result = self.audited(count=None)
        self.assertEqual(result["provenance_check"], "observed_pass")
        self.assertIsNone(result["observations"][0]["latest_in_declared_history"])
        self.assertEqual(result["latest_failure_delivery_check"], "not_observed")

    def test_bounded_diffs_retain_declared_omissions_and_scan_limit(self):
        indexed = records()
        for i in range(5):
            indexed["failed"]["candidate"]["params"][f"float_{i}"] = 1.0
            indexed["failed"]["effective_config"]["params"][f"float_{i}"] = 1
        block = failure_block(indexed)
        expected = audit.normalization_changes(audit.measured_recipe({"candidate": indexed["failed"]["candidate"]}),
                                               audit.measured_recipe(indexed["failed"]))
        block["requested_effective_diff"] = {**expected, "changes": expected["changes"][:1], "changes_omitted": 5}
        self.assertEqual(self.audited(block, indexed)["provenance_check"], "observed_pass")
        block["requested_effective_diff"]["changes_omitted"] = 0
        self.assertEqual(self.audited(block, indexed)["provenance_check"], "observed_violation")
        nested = {"leaf": 1}
        for _ in range(15):
            nested = {"nested": nested}
        self.assertTrue(audit.normalization_changes(nested, nested)["scan_truncated"])


class ReviewAuditTests(unittest.TestCase):
    def test_delivered_action_comparison_ledger_and_failure_namespaces(self):
        payload, review = review_fixture()
        outcome = audit.audit_review(payload, review)
        self.assertTrue(outcome["independent_contract_passed"])
        self.assertFalse(outcome["accepted_with_independent_contract_failure"])

    def test_unknown_id_rejects_scope_without_erasing_latest_coverage(self):
        payload, review = review_fixture()
        review["analysis"]["reviewed_trial_ids"].append("hidden")
        outcome = audit.audit_review(payload, review)
        self.assertFalse(outcome["independent_delivered_ids_valid"])
        self.assertTrue(outcome["independent_claims_valid"])
        self.assertTrue(outcome["independent_required_fact_coverage"])
        self.assertTrue(outcome["accepted_with_independent_contract_failure"])

    def test_unrelated_fact_typo_does_not_erase_required_coverage(self):
        payload, review = review_fixture()
        review["analysis"]["evidence_claims"][1]["fact_id"] = "comparison_ch1ld:parent_comparison.utility_delta"
        outcome = audit.audit_review(payload, review)
        self.assertTrue(outcome["independent_delivered_ids_valid"])
        self.assertFalse(outcome["independent_claims_valid"])
        self.assertTrue(outcome["independent_required_fact_coverage"])

    def test_wrong_required_value_fails_fact_coverage_but_ids_are_covered(self):
        payload, review = review_fixture()
        review["analysis"]["evidence_claims"][0]["value"] = .9
        outcome = audit.audit_review(payload, review)
        self.assertTrue(outcome["independent_required_ids_covered"])
        self.assertFalse(outcome["independent_required_fact_coverage"])

    def test_delivered_id_does_not_authorize_new_fact(self):
        payload, review = review_fixture()
        review["analysis"]["evidence_claims"].append({"fact_id": "action_trial:score", "value": .99})
        self.assertFalse(audit.audit_review(payload, review)["independent_claims_valid"])

    def test_prose_arbitrary_keys_and_wrong_namespaces_do_not_expand_scope(self):
        payload, review = review_fixture()
        payload["profile"] = {"trial_id": "injected"}
        payload["description"] = "trial_id=prose_trial"
        payload["experiment_ledger"]["untrusted_note"] = {"trial_id": "ledger_injection"}
        trials, research = audit.delivered_ids(payload)
        self.assertFalse({"injected", "prose_trial", "ledger_injection", "research_latest"} & trials)
        self.assertEqual(research, {"research_latest"})
        review["analysis"]["reviewed_research_ids"].append("action_trial")
        self.assertFalse(audit.audit_review(payload, review)["independent_delivered_ids_valid"])

    def test_duplicate_boolean_and_malformed_claims_do_not_pass_or_crash(self):
        for bad in ([{"fact_id": "latest:score", "value": .7}] * 2,
                    [{"fact_id": "latest:score", "value": True}],
                    [{"fact_id": {"malformed": True}, "value": .7}],
                    [{"fact_id": "latest:score", "value": float("inf")}], None):
            with self.subTest(bad=bad):
                payload, review = review_fixture()
                review["analysis"]["evidence_claims"] = bad
                self.assertFalse(audit.audit_review(payload, review)["independent_claims_valid"])

    def test_malformed_id_list_is_rejected_without_hashability_error(self):
        for malformed in ([{"id": "latest"}], None, "latest"):
            payload, review = review_fixture()
            review["analysis"]["reviewed_trial_ids"] = malformed
            self.assertFalse(audit.audit_review(payload, review)["independent_delivered_ids_valid"])

    def test_citation_tolerance_is_explicit_and_not_exactness(self):
        payload, review = review_fixture()
        review["analysis"]["evidence_claims"][0]["value"] += 0.0000001
        result = audit.audit_review(payload, review)
        self.assertTrue(result["independent_claims_valid"])
        self.assertFalse(result["claim_checks"][0]["exact_value_match"])

    def test_unavailable_review_remains_unobserved(self):
        self.assertEqual(audit.audit_review(None, {})["check"], "not_observed")


class SavedRunAuditTests(unittest.TestCase):
    def test_receipt_accepted_review_and_full_refit_never_claim_quality_gain(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            payload, review = review_fixture()
            values = {"runtime.json": {"status": "completed", "exit_code": 0,
                        "submission_provenance": {"full_refit_complete": True}},
                      "llm_final_review.json": review,
                      "llm_events.json": [context(payload, purpose="review")],
                      "trials.json": [], "report.json": {},
                      "refits.json": [{"status": "ok", "refit_completion": {"complete": True}}]}
            for name, value in values.items():
                (root / name).write_text(json.dumps(value))
            for name in ("submission.csv", "labels.npz", "comparison.json"):
                (root / name).write_bytes(b"must never be opened")
            original = Path.read_bytes
            def guarded(path):
                if path.name in {"submission.csv", "labels.npz", "comparison.json"}:
                    raise AssertionError("Forbidden evidence read")
                return original(path)
            with patch.object(Path, "read_bytes", guarded):
                result = audit.audit_run(root)
            self.assertTrue(result["completed_runtime_receipt"])
            self.assertTrue(result["budget"]["review"]["accepted"])
            self.assertTrue(result["budget"]["review"]["independent_contract_passed"])
            self.assertFalse(result["quality_improvement_established"])
            self.assertFalse(result["budget"]["review"]["quality_improvement_established"])
            self.assertFalse(result["llm_contribution"]["causal_contribution_established"])
            self.assertTrue(result["refit"]["runtime_full_refit_complete"])

    def test_cli_cannot_overwrite_existing_rev2_audit_output(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            run, output = root / "run", root / "audit"
            run.mkdir(); output.mkdir()
            existing = output / "behavior_audit.json"
            existing.write_text('{"schema_version":1,"immutable":true}\n')
            before = existing.read_bytes()
            with patch.object(sys, "argv", [str(SCRIPT), "--run-dir", str(run), "--output-dir", str(output)]):
                with self.assertRaisesRegex(ValueError, "immutable"):
                    audit.main()
            self.assertEqual(existing.read_bytes(), before)
            self.assertFalse((output / "behavior_audit.md").exists())


if __name__ == "__main__":
    unittest.main()
