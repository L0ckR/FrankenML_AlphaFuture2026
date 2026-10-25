"""Report-only final JSON joins; no training or outer evaluator reads."""
from __future__ import annotations

import copy
import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import summarize_v15 as report


class V15SummaryTests(unittest.TestCase):
    def examples(self):
        agents = {"protocol_sha256": "agent-protocol", "archive_sha256": "current-release",
                  "reference_protocol_sha256": "reference-protocol", "previous_archive_sha256": "previous-release",
                  "suite_gates": {"all_reference_runs_completed_before_outer": True}, "passed": True, "cases": []}
        refs = {"protocol_sha256": "reference-protocol", "passed": True, "cases": []}
        recipes = [("ranking", "ndcg_at_10", [.5, .6, .7], .8),
                   ("anomaly", "roc_auc", [.9, .8, .7], .75),
                   ("regression", "rmse", [1.4, 1.2, 1.0], 1.1),
                   ("text", "roc_auc", [.7, .75, .75], .8)]
        for name, metric, scores, ref_score in recipes:
            modes = {}
            for mode, score in zip(report.MODES, scores):
                modes[mode] = {"passed": True, "outer_metrics": {metric: score}, "error": None, "wall_seconds": 5.,
                    "failure_diagnostics": {"failed_checks": [], "failed_trials": [], "api_errors": []},
                    "llm_audit": {"passed": True, "gates": {"claims": True}, "usage": {
                        "calls_attempted": 3, "http_successful_calls": 2, "successful_calls": 2,
                        "calls_without_complete_usage": 1, "output_budget_charged": 600},
                        "real_responses": 2, "trained_llm_trials": 2, "novel_relative_to_observed_builtin_trials": 2,
                        "verified_evidence_claims_trained_trials": 2, "changed_generated_feature_trained_trials": 1,
                        "selected_llm_weight": .25, "selected_llm_trial_ids": ["t4"]}}
            agents["cases"].append({"case": name, "task_type": name, "metric": metric,
                                    "same_inner_split": True, "modes": modes})
            refs["cases"].append({"case": name, "passed": True, "primary_selected_using_outer": False,
                "primary_method": "preregistered", "outer_metrics": {metric: ref_score},
                "all_predeclared_methods": {"preregistered": {metric: ref_score}, "secondary": {metric: 1.0}}})
        return agents, refs

    def test_metric_direction_and_no_secondary_reselection(self):
        agents, refs = self.examples()
        summary = report.build_summary(agents, refs)
        rank, anomaly, regression, text = summary["cases"]
        self.assertAlmostEqual(rank["modes"]["adaptive"]["reference_gap_positive_means_worse"], .1)
        self.assertAlmostEqual(regression["modes"]["adaptive"]["reference_gap_positive_means_worse"], -.1)
        self.assertAlmostEqual(regression["adaptive_vs_offline"]["improvement_positive"], .2)
        self.assertEqual(rank["reference"]["primary_method"], "preregistered")
        self.assertEqual(rank["reference"]["score"], .8)
        counts = summary["paired_comparisons"]["adaptive_vs_offline"]
        self.assertEqual((counts["improved"], counts["worse"], counts["equal"]), (2, 1, 1))
        self.assertFalse(summary["outer_arrays_read_by_summarizer"])

    def test_successful_reference_nullable_worker_failure_and_nested_receipt(self):
        for failure in (None, {}):
            agents, refs = self.examples()
            for item in refs["cases"]:
                item["run_result"] = {"case": item["case"], "completed": True, "passed_pre_outer": True,
                    "returncode": 0, "worker_failure": failure, "outer_labels_opened": False,
                    "prediction_freeze": {"completed": True, "primary_method": "preregistered",
                        "methods": ["preregistered"], "protocol_sha256": "reference-protocol",
                        "prediction_sha256": "never-open-this-prediction-file", "outer_labels_opened": False,
                        "primary_selected_using_outer": False, "details": {"trials": []}}}
            summary = report.build_summary(agents, refs)
            self.assertTrue(summary["protocol_passed"])
            self.assertTrue(all(row["reference"]["worker_error"] == "" for row in summary["cases"]))
            self.assertTrue(all(row["reference"]["returncode"] == 0 for row in summary["cases"]))
            self.assertIn("primary", report.markdown(summary))

    def test_failed_mode_and_different_split_are_not_counted_as_wins(self):
        agents, refs = self.examples()
        agents["cases"][0]["modes"]["adaptive"]["passed"] = False
        agents["cases"][2]["same_inner_split"] = False
        summary = report.build_summary(agents, refs)
        self.assertFalse(summary["protocol_passed"])
        self.assertEqual(summary["paired_comparisons"]["adaptive_vs_offline"]["eligible"], 2)
        self.assertEqual(summary["paired_comparisons"]["adaptive_vs_offline"]["improved"], 0)
        self.assertEqual(summary["cases"][0]["modes"]["adaptive"]["score"], .7)
        self.assertIn("†", report.markdown(summary))

    def test_mismatched_or_incomplete_comparisons_are_rejected(self):
        agents, refs = self.examples()
        for mutate in (
            lambda a, r: r.update(protocol_sha256="wrong"),
            lambda a, r: r["cases"].pop(),
            lambda a, r: a["suite_gates"].update(all_reference_runs_completed_before_outer=False),
            lambda a, r: a["cases"][0]["modes"].pop("previous_offline"),
            lambda a, r: r["cases"][0].update(primary_selected_using_outer=True),
            lambda a, r: a["cases"][0].update(metric="unknown-metric")):
            first, second = copy.deepcopy(agents), copy.deepcopy(refs)
            mutate(first, second)
            with self.assertRaises(ValueError):
                report.build_summary(first, second)

    def test_actual_failure_field_names_and_usage_are_retained_and_redacted(self):
        agents, refs = self.examples()
        mode = agents["cases"][0]["modes"]["adaptive"]
        mode["failure_diagnostics"]["failed_trials"] = [{"trial_id": "t3", "family": "lof", "status": "error",
                                                        "error": "oc_sk_fake_example_secret_123456"}]
        mode["failure_diagnostics"]["api_errors"] = [{"call": 1, "purpose": "planner", "http_status": 401,
                                                      "error": "Bearer token12345678"}]
        summary = report.build_summary(agents, refs)
        llm = summary["cases"][0]["llm"]
        self.assertEqual(len(llm["failed_trials"]), 1)
        self.assertEqual(llm["usage"]["calls_without_complete_usage"], 1)
        self.assertEqual(llm["usage"]["output_budget_charged"], 600)
        self.assertNotIn("fake_example_secret", json.dumps(summary))
        self.assertNotIn("token12345678", report.markdown(summary))

    def test_cli_reads_only_two_explicit_final_jsons_and_refuses_overwrite(self):
        agents, refs = self.examples()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            first, second = root / "agents.json", root / "references.json"
            first.write_text(json.dumps(agents))
            second.write_text(json.dumps(refs))
            # A tempting adjacent evaluator must never be opened or discovered.
            (root / "outer_labels.npz").write_bytes(b"must not read")
            output = root / "summary"
            seen = []
            original = Path.read_bytes
            def only_comparisons(path):
                self.assertIn(path, {first, second})
                seen.append(path)
                return original(path)
            args = ["--agent-comparison", str(first), "--reference-comparison", str(second),
                    "--output-root", str(output)]
            with patch.object(Path, "read_bytes", only_comparisons), contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(report.main(args), 0)
                with self.assertRaises(FileExistsError):
                    report.main(args)
            self.assertEqual(seen, [first, second])
            self.assertTrue((output / "summary.md").is_file())
            summary = json.loads((output / "summary.json").read_text())
            self.assertEqual(set(summary["source_comparisons"]), {"agents", "references"})


if __name__ == "__main__":
    unittest.main()
