"""Structured research claims must refer to actual compact visible evidence."""
from pathlib import Path
import copy
import json
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from frankenml_research import make_observed_facts, validate_evidence_claims


class ResearchEvidenceTests(unittest.TestCase):
    def test_only_allowlisted_visible_observations_become_facts(self):
        payload = {"evidence": [{"trial_id": "t3", "status": "ok", "score": 1.25, "utility": -1.25,
            "candidate": {"hypothesis": "Score is 999", "score": 999},
            "effective_parent_diff": {"semantic_change": True},
            "diagnostics": {"anomaly": {"nondegenerate": True, "labels_used": False,
                "external_quality_observable": False, "perturbation_probe": {"rank_correlation": .95}}}}],
            "profile": {"score": 999}, "raw_history": [{"trial_id": "hidden", "score": 999}],
            "observed_facts": [{"fact_id": "fake:score", "value": 999}],
            "parent_comparisons": [{"child_id": "t3", "parent_id": "t2", "utility_delta": .1}]}
        facts = make_observed_facts(payload)
        indexed = {row["fact_id"]: row["value"] for row in facts}
        self.assertEqual(indexed["t3:score"], 1.25)
        self.assertEqual(indexed["t3:parent_comparison.utility_delta"], .1)
        self.assertEqual(indexed["t3:anomaly.perturbation_probe.rank_correlation"], .95)
        self.assertIs(indexed["t3:anomaly.external_quality_observable"], False)
        self.assertFalse(any("fake" in name or "hidden" in name or "hypothesis" in name for name in indexed))
        self.assertEqual([row["fact_id"] for row in facts], sorted(indexed))

    def test_feature_hypothesis_parent_and_failure_are_citable(self):
        facts = make_observed_facts({"measured_parent": {"trial_id": "p", "status": "ok", "score": .8},
            "recent_experiments": [{"trial_id": "failed", "status": "error", "score": None,
                "failure": {"category": "feature_generation"}}]})
        claims = [{"fact_id": "p:score", "value": .8},
                  {"fact_id": "failed:failure.category", "value": "feature_generation"}]
        audit = validate_evidence_claims({"evidence_claims": claims}, facts)
        self.assertTrue(audit["passed"])
        self.assertEqual(audit["claims_checked"], 2)
        self.assertNotIn("failed:score", {row["fact_id"] for row in facts})

    def test_conflicting_copies_are_removed_deterministically(self):
        a = {"trial_id": "t", "score": 1., "status": "ok"}
        b = {"trial_id": "t", "score": 2., "status": "ok"}
        forward = make_observed_facts({"evidence": [a, b], "parents": [a]})
        reverse = make_observed_facts({"evidence": [b, a], "parents": [a]})
        self.assertEqual(forward, reverse)
        self.assertEqual(forward, [{"fact_id": "t:status", "value": "ok"}])
        wrong_types = make_observed_facts({"evidence": [{"trial_id": "t", "score": True,
            "utility": "0.8", "status": 1, "effective_parent_diff": {"semantic_change": 1}}]})
        self.assertEqual(wrong_types, [])

    def test_empty_history_requires_nothing_but_existing_evidence_does(self):
        self.assertEqual(validate_evidence_claims({}, [])["status"], "not_required")
        facts = make_observed_facts({"evidence": [{"trial_id": "t", "score": .7}]})
        audit = validate_evidence_claims({}, facts)
        self.assertFalse(audit["passed"])
        self.assertEqual(audit["errors"][0]["reason"], "missing_evidence_claims")
        self.assertTrue(validate_evidence_claims({}, facts, require=False)["passed"])
        # Disabling the requirement permits missing claims, never fabricated ones.
        self.assertFalse(validate_evidence_claims({"evidence_claims": [{"fact_id": "t:score", "value": 1}]},
                                                 facts, require=False)["passed"])

    def test_numeric_rounding_is_absolute_not_relative(self):
        facts = [{"fact_id": "t:score", "value": 1.23456789}, {"fact_id": "big:score", "value": 1e10}]
        for number, accepted in ((1.234568, True), (1.23456, False), ("1.23456789", False), (True, False)):
            with self.subTest(value=number):
                audit = validate_evidence_claims({"evidence_claims": [{"fact_id": "t:score", "value": number}]}, facts)
                self.assertEqual(audit["passed"], accepted)
        audit = validate_evidence_claims({"evidence_claims": [{"fact_id": "big:score", "value": 1e10 + 1}]}, facts)
        self.assertFalse(audit["passed"])

    def test_sign_error_in_measured_improvement_is_rejected(self):
        facts = make_observed_facts({"parent_comparisons": [{"child_id": "c", "parent_id": "p", "utility_delta": -.08}]})
        for value, expected in ((.08, False), (-.08, True)):
            audit = validate_evidence_claims({"evidence_claims": [
                {"fact_id": "c:parent_comparison.utility_delta", "value": value}]}, facts)
            self.assertEqual(audit["passed"], expected)

    def test_nonfinite_values_unknown_ids_and_bool_number_confusion(self):
        facts = [{"fact_id": "t:score", "value": .5}, {"fact_id": "t:anomaly.nondegenerate", "value": True}]
        for claim in ({"fact_id": "missing", "value": .5}, {"fact_id": "t:score", "value": float("nan")},
                      {"fact_id": "t:score", "value": float("inf")},
                      {"fact_id": "t:anomaly.nondegenerate", "value": 1},
                      {"fact_id": "t:score", "value": [0.5]}):
            audit = validate_evidence_claims({"evidence_claims": [claim]}, facts)
            self.assertFalse(audit["passed"])
            json.dumps(audit, allow_nan=False)
        actual = make_observed_facts({"evidence": [{"trial_id": "t", "score": float("nan"), "utility": float("inf")}]})
        self.assertEqual(actual, [])

    def test_malformed_duplicate_and_corrupt_catalog_rejected(self):
        facts = [{"fact_id": "t:score", "value": .5}]
        for claims in (None, {}, [None], [{"fact_id": "t:score"}],
                       [{"fact_id": "t:score", "value": .5}] * 2):
            self.assertFalse(validate_evidence_claims({"evidence_claims": claims}, facts)["passed"])
        self.assertFalse(validate_evidence_claims({}, [{"fact_id": "t:score", "value": float("nan")}])["passed"])

    def test_prose_is_not_misrepresented_as_verified_reasoning(self):
        facts = [{"fact_id": "t:status", "value": "ok"}]
        candidate = {"hypothesis": "This proves world best accuracy", "evidence_claims": [{"fact_id": "t:status", "value": "ok"}]}
        before = copy.deepcopy(candidate)
        audit = validate_evidence_claims(candidate, facts)
        self.assertTrue(audit["passed"])
        self.assertIn("not verified", audit["scope"])
        self.assertEqual(candidate, before)

    def test_ranking_observations_preserve_uncertainty_and_query_counts(self):
        ranking = {"paired_queries": {"mean_delta": .002, "standard_error": .005,
            "informative_queries": 40, "improved_queries": 15, "worsened_queries": 20},
            "query_error_summary": {"mean_ndcg": .75, "queries": 45}}
        facts = make_observed_facts({"evidence": [{"trial_id": "rank", "diagnostics": ranking}]})
        self.assertEqual(len(facts), 7)
        self.assertTrue(validate_evidence_claims({"evidence_claims": facts}, facts)["passed"])
        claimed = [{"fact_id": "rank:paired_queries.mean_delta", "value": -.002}]
        self.assertFalse(validate_evidence_claims({"evidence_claims": claimed}, facts)["passed"])


if __name__ == "__main__":
    unittest.main()
