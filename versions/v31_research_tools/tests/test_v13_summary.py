"""Saved-artifact provenance and reporting checks; no model fitting or labels."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("v13_summary", ROOT / "scripts/summarize_v13_benchmark.py")
summary = importlib.util.module_from_spec(spec)
spec.loader.exec_module(summary)


class V13SummaryTests(unittest.TestCase):
    def fixture(self):
        code = "def transform(X):\n    Y=X.copy()\n    Y['ratio']=Y['a']/(1+Y['b'].abs())\n    return Y\n"
        parent = {"trial_id": "llm0", "origin": "llm", "status": "ok", "training_completed": True,
                  "feature_applied": True, "feature_code_sha256": summary.code_hash(code),
                  "candidate": {"family": "lightgbm", "feature_code": code}}
        child = {"trial_id": "builtin1", "origin": "builtin", "status": "ok",
                 "candidate": {"family": "catboost", "parent_id": "llm0", "feature_code": code}}
        events = [{"event": "request", "call": 2},
                  {"event": "response", "call": 2, "status": "ok", "response_model": "real_model",
                   "purpose": "feature_coder", "response": json.dumps({"feature_code": code})},
                  {"event": "feature_code", "candidate": {"feature_code": code}}]
        report = {"selection": {"members": [{"trial_id": "builtin1", "weight": 1.}]}}
        return report, [parent, child], events

    def test_builtin_mutation_retains_verified_llm_code_provenance(self):
        provenance = summary.trace_llm_provenance(*self.fixture())
        self.assertEqual(provenance["direct_llm_weight"], 0.)
        self.assertEqual(provenance["verified_llm_code_weight"], 1.)
        self.assertEqual(provenance["builtin_llm_descendant_weight"], 1.)
        self.assertEqual(provenance["any_llm_provenance_weight"], 1.)

    def test_code_without_real_api_evidence_is_not_verified(self):
        report, trials, events = self.fixture()
        events = [event for event in events if event["event"] != "response"]
        provenance = summary.trace_llm_provenance(report, trials, events)
        self.assertEqual(provenance["verified_llm_code_weight"], 0.)
        self.assertEqual(provenance["builtin_llm_descendant_weight"], 1.)

    def test_overlapping_direct_and_code_weight_is_counted_once(self):
        report, trials, events = self.fixture()
        report["selection"]["members"] = [{"trial_id": "llm0", "weight": .6}, {"trial_id": "builtin1", "weight": .4}]
        provenance = summary.trace_llm_provenance(report, trials, events)
        self.assertAlmostEqual(provenance["direct_llm_weight"], .6)
        self.assertAlmostEqual(provenance["verified_llm_code_weight"], 1.)
        self.assertAlmostEqual(provenance["any_llm_provenance_weight"], 1.)

    def test_secondary_outer_best_does_not_replace_primary(self):
        reference = {"passed": True, "primary_method": "fixed_primary", "outer_metrics": {"roc_auc": .8},
                     "all_predeclared_methods": {"fixed_primary": {"roc_auc": .8}, "secondary": {"roc_auc": .95}}}
        record = summary.reference_summary(reference, "roc_auc")
        self.assertEqual(record["primary_metric"], .8)
        self.assertEqual(record["primary_method"], "fixed_primary")
        self.assertEqual(record["best_observed_secondary_metric"], .95)
        self.assertAlmostEqual(summary.improvement(.9, .8, "roc_auc"), .1)
        self.assertAlmostEqual(summary.improvement(4., 5., "rmse"), 1.)

    def test_saved_report_cannot_redirect_reader_outside_task(self):
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            report = base / "runs/adaptive/case/task/frankenml_report.json"
            report.parent.mkdir(parents=True)
            report.write_text(json.dumps({"run_directory": str(base / "outside")}))
            with self.assertRaisesRegex(ValueError, "outside"):
                summary.saved_run_artifacts(base / "comparison.json", "case", "adaptive")

    def test_synthetic_completed_summary_preserves_failed_gate_and_unknown_counts(self):
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            comparison_path = base / "comparison.json"
            mode = {"passed": True, "outer_metrics": {"rmse": 2.}, "wall_seconds": 10,
                    "llm_audit": {"eligible": True, "usage": {}, "gates": {}, "feedback_evidence": []}}
            adaptive = {**mode, "passed": False, "outer_metrics": {"rmse": 1.},
                        "failure_diagnostics": {"failed_llm_gates": ["no_real_responses"]}}
            comparison_path.write_text(json.dumps({"passed": False, "cases": [{"case": "synthetic", "metric": "rmse", "task_type": "regression",
                "same_inner_split": True, "modes": {"offline": mode, "adaptive": adaptive}}]}))
            reference = base / "references/supervised/synthetic/result.json"
            reference.parent.mkdir(parents=True)
            reference.write_text(json.dumps({"case": "synthetic", "passed": True, "winner": "fixed", "outer_metrics": {"rmse": 1.5}}))
            result = summary.summarize(comparison_path, base / "references")
            self.assertEqual(result["cases"][0]["adaptive_improvement_over_offline"], 1.)
            self.assertEqual(result["task_families"]["regression"]["valid_llm_pairs"], 0)
            self.assertIsNone(result["totals"]["adaptive"]["counts"]["all_trials_attempted"])
            self.assertIn("no_real_responses", summary.markdown(result))


if __name__ == "__main__":
    unittest.main()
