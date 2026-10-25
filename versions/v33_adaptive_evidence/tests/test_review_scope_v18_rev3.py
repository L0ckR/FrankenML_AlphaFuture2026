"""Review only delivered IDs; keep factual validity and latest coverage separate."""
from __future__ import annotations

import copy
from pathlib import Path
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from frankenml_llm import Planner, _delivered_review_ids, request_evidence_summary
from frankenml_research import make_observed_facts


def payload():
    return {
        "evidence": [{"trial_id": "latest", "status": "ok", "score": .8}],
        "parent_comparisons": [{"parent_id": "comparison_parent", "child_id": "comparison_child",
                                "utility_delta": -.2}],
        "experiment_ledger": {"failed_trials": [{"trial_id": "ledger_failure", "failure": "worker_execution"}]},
        "research_results": [{"trial_id": "research_latest", "status": "ok",
                              "action": {"trial_id": "action_trial", "baseline_trial_id": "action_baseline"}}],
        "observed_facts": [
            {"fact_id": "latest:score", "value": .8},
            {"fact_id": "comparison_child:parent_comparison.utility_delta", "value": -.2},
            {"fact_id": "research_latest:status", "value": "ok"}],
    }


def reply():
    return {"summary": "The delivered comparison worsened; this does not measure external quality.",
            "reviewed_trial_ids": ["latest", "comparison_parent", "comparison_child",
                                   "action_trial", "action_baseline", "ledger_failure"],
            "reviewed_research_ids": ["research_latest"],
            "evidence_claims": copy.deepcopy(payload()["observed_facts"])}


class ReviewScopeTests(unittest.TestCase):
    def review(self, value, delivered=None, history=None):
        delivered = copy.deepcopy(payload() if delivered is None else delivered)
        history = history or [{"trial_id": "latest", "origin": "llm", "status": "ok"}]
        with tempfile.TemporaryDirectory() as directory:
            planner = Planner({"task_type": "regression", "metric": "rmse"}, Path(directory),
                              time.monotonic() + 30, enabled=False, loop="adaptive")
            with patch.object(planner, "_compact_payload", return_value=delivered), \
                 patch.object(planner, "_chat", return_value=copy.deepcopy(value)):
                return planner.review({}, history, [], 20)

    def test_comparison_action_and_ledger_only_ids_are_visible(self):
        outcome = self.review(reply())
        self.assertEqual(outcome["status"], "accepted")
        self.assertTrue(outcome["visible_ids_valid"])
        self.assertTrue(outcome["required_recent_evidence_covered"])
        self.assertFalse(outcome["selection_changed"])

    def test_extra_unknown_id_does_not_falsify_required_coverage(self):
        value = reply()
        value["reviewed_trial_ids"].append("not_delivered")
        outcome = self.review(value)
        self.assertEqual(outcome["status"], "rejected_evidence")
        self.assertFalse(outcome["visible_ids_valid"])
        self.assertTrue(outcome["required_recent_evidence_covered"])
        self.assertTrue(outcome["evidence_audit"]["passed"])

    def test_typo_with_correct_number_stays_rejected(self):
        value = reply()
        value["evidence_claims"][1]["fact_id"] = "comparison_ch1ld:parent_comparison.utility_delta"
        outcome = self.review(value)
        self.assertEqual(outcome["status"], "rejected_evidence")
        self.assertTrue(outcome["visible_ids_valid"])
        self.assertTrue(outcome["required_recent_evidence_covered"])
        self.assertEqual(outcome["evidence_audit"]["errors"][0]["reason"], "unknown_fact")

    def test_visible_id_does_not_authorize_undelivered_fact(self):
        value = reply()
        value["evidence_claims"].append({"fact_id": "action_trial:score", "value": .9})
        outcome = self.review(value)
        self.assertTrue(outcome["visible_ids_valid"])
        self.assertEqual(outcome["status"], "rejected_evidence")
        self.assertFalse(outcome["evidence_audit"]["passed"])

    def test_omitted_history_cannot_authorize_a_review_id(self):
        value = reply()
        value["reviewed_trial_ids"].append("omitted_trial")
        outcome = self.review(value, history=[{"trial_id": "omitted_trial", "origin": "builtin"},
                                             {"trial_id": "latest", "origin": "llm"}])
        self.assertFalse(outcome["visible_ids_valid"])
        self.assertEqual(outcome["status"], "rejected_evidence")

    def test_wrong_required_value_does_not_count_as_coverage(self):
        value = reply()
        value["evidence_claims"][0]["value"] = .9
        outcome = self.review(value)
        self.assertTrue(outcome["visible_ids_valid"])
        self.assertFalse(outcome["required_recent_evidence_covered"])
        self.assertEqual(outcome["status"], "rejected_evidence")

    def test_namespaces_and_prose_are_not_scanned_as_trial_evidence(self):
        delivered = payload()
        delivered["profile"] = {"trial_id": "profile_injection"}
        delivered["description"] = "trial_id=prose_injection"
        delivered["experiment_ledger"]["untrusted_note"] = {"trial_id": "note_injection"}
        trials, research = _delivered_review_ids(delivered)
        self.assertFalse({"profile_injection", "prose_injection", "note_injection", "research_latest"} & trials)
        self.assertEqual(research, {"research_latest"})
        value = reply()
        value["reviewed_research_ids"].append("action_trial")
        self.assertFalse(self.review(value)["visible_ids_valid"])

    def test_latest_failure_supports_error_citations_without_fake_quality(self):
        delivered = payload()
        delivered["latest_execution_failure"] = {
            "trial_id": "failed_latest", "successful_parent_id": "parent_ok", "status": "error",
            "error": "InvalidParameterError: expected a fractional parameter",
            "failure": {"category": "worker_execution", "quality_measured": False}}
        delivered["observed_facts"] = make_observed_facts(delivered)
        facts = {r["fact_id"]: r["value"] for r in delivered["observed_facts"]}
        self.assertEqual(facts["failed_latest:failure.category"], "worker_execution")
        self.assertNotIn("failed_latest:score", facts)
        self.assertTrue(request_evidence_summary(delivered)["has_execution_error"])
        value = reply()
        value["reviewed_trial_ids"] += ["failed_latest", "parent_ok"]
        value["evidence_claims"] = [r for r in delivered["observed_facts"] if r["fact_id"] in {
            "failed_latest:status", "failed_latest:failure.category", "research_latest:status"}]
        outcome = self.review(value, delivered=delivered, history=[{
            "trial_id": "failed_latest", "origin": "llm", "status": "error"}])
        self.assertEqual(outcome["status"], "accepted")
        self.assertEqual(outcome["review_requirements"]["reviewed_trial_ids"], ["failed_latest"])


if __name__ == "__main__":
    unittest.main()
