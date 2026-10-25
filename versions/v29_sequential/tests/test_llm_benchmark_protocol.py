"""The live-LLM benchmark must not certify fallback or fabricated agency."""
from __future__ import annotations

import copy
import importlib.util
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("llm_benchmark", ROOT / "scripts/run_llm_benchmark.py")
benchmark = importlib.util.module_from_spec(spec)
spec.loader.exec_module(benchmark)


class LLMBenchmarkProtocolTests(unittest.TestCase):
    def evidence(self):
        parent = {"trial_id": "t0", "origin": "builtin", "status": "ok", "score": .7, "utility": .7,
                  "candidate": {"family": "lightgbm", "params": {"num_leaves": 31}},
                  "worker_started": True, "training_completed": True}
        child = {"trial_id": "t1", "origin": "llm", "status": "ok", "score": .72, "utility": .72,
                 "candidate": {"family": "lightgbm", "params": {"num_leaves": 15}, "parent_id": "t0"},
                 "worker_started": True, "training_completed": True}
        report = {"llm_usage": {"http_successful_calls": 1, "successful_calls": 1, "calls_attempted": 1},
                  "selection": {"members": [{"trial_id": "t1", "weight": .5}, {"trial_id": "t0", "weight": .5}]}}
        events = [{"event": "request", "call": 1, "purpose": "planner", "request_sha256": "request-hash",
                   "evidence_summary": {"trial_evidence": [{"trial_id": "t0", "status": "ok", "score": .7, "utility": .7,
                                                            "diagnostic_keys": ["residual_quantiles"]}]}},
                  {"event": "response", "call": 1, "status": "ok", "request_sha256": "request-hash",
                   "response_model": "real-provider-model", "response": '{"candidates":[{}]}'}]
        return report, [parent, child], events

    def test_origin_flag_and_successful_model_do_not_certify_real_llm(self):
        report, trials, events = self.evidence()
        audit = benchmark.audit_llm(report, trials, [], "adaptive")
        self.assertFalse(audit["passed"])
        self.assertFalse(audit["gates"]["responses_have_request_and_model_evidence"])
        self.assertEqual(audit["selected_llm_weight"], .5)

    def test_measured_novel_training_with_feedback_passes_without_forced_code_per_case(self):
        report, trials, events = self.evidence()
        audit = benchmark.audit_llm(report, trials, events, "adaptive")
        self.assertTrue(audit["passed"])
        self.assertEqual(audit["generated_feature_trained_trials"], 0)
        self.assertAlmostEqual(audit["lineage"][0]["utility_delta_from_parent"], .02)

    def test_builtin_recipe_relabeling_does_not_count_as_novel(self):
        report, trials, events = self.evidence()
        trials[1]["candidate"]["params"] = copy.deepcopy(trials[0]["candidate"]["params"])
        self.assertFalse(benchmark.audit_llm(report, trials, events, "adaptive")["passed"])

    def test_untrained_feature_request_is_not_executed_code(self):
        report, trials, events = self.evidence()
        trials[1].update(feature_applied=True, feature_code_sha256="hash", training_completed=False)
        trials[1]["candidate"]["feature_code"] = "def transform(X): return X"
        audit = benchmark.audit_llm(report, trials, events, "adaptive")
        self.assertEqual(audit["generated_feature_trained_trials"], 0)
        self.assertFalse(audit["passed"])

    def test_feedback_outcome_must_match_observed_trial(self):
        report, trials, events = self.evidence()
        events[0]["evidence_summary"]["trial_evidence"][0]["score"] = .99
        audit = benchmark.audit_llm(report, trials, events, "adaptive")
        self.assertFalse(audit["passed"])
        self.assertEqual(audit["feedback_mismatches"][0]["reason"], "outcome_mismatch")

    def test_failure_then_later_feedback_requires_error_evidence(self):
        report, trials, events = self.evidence()
        trials.insert(0, {"trial_id": "failed", "status": "failed", "error": "Model resource failure",
                          "candidate": {"family": "catboost"}})
        audit = benchmark.audit_llm(report, trials, events, "adaptive")
        self.assertFalse(audit["gates"]["prior_execution_failure_feedback_when_applicable"])
        events[0]["evidence_summary"]["trial_evidence"].append({"trial_id": "failed", "status": "failed",
                          "error_sha256": benchmark.sha_text("Model resource failure")})
        audit = benchmark.audit_llm(report, trials, events, "adaptive")
        self.assertTrue(audit["passed"])

    def test_offline_must_not_have_api_activity(self):
        report, trials, events = self.evidence()
        self.assertFalse(benchmark.audit_llm(report, trials, events, "offline")["passed"])
        self.assertTrue(benchmark.audit_llm({"llm_usage": {"calls_attempted": 0}}, trials[:1], [], "offline")["passed"])

    def test_credentials_are_required_by_name_and_never_reported(self):
        with patch.dict("os.environ", {"OPENAI_MODEL": "m", "OPENAI_BASE_URL": "https://provider.example/v1"}, clear=True):
            with self.assertRaisesRegex(ValueError, "OPENAI_API_KEY"):
                benchmark.provider_identity(require_key=True)
        clean = benchmark.redactor(["private-long-secret"])
        self.assertNotIn("private-long-secret", clean('{"error":"private-long-secret"}'))
        self.assertNotIn("token-value", clean("Authorization: Bearer token-value"))


if __name__ == "__main__":
    unittest.main()
