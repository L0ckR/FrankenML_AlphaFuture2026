"""Three-mode, two-release benchmark barriers and semantic LLM evidence."""
from __future__ import annotations

from argparse import Namespace
import contextlib
import copy
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
import zipfile

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import run_v15_llm_benchmark as benchmark
import run_v15_references as reference


class V15EvidenceTests(unittest.TestCase):
    def evidence(self):
        facts = [{"fact_id": "t0:score", "value": .7}]
        catalogue_sha = benchmark.sha_text(json.dumps(facts, ensure_ascii=False, sort_keys=True,
                                                     separators=(",", ":"), allow_nan=False))
        parent = {"trial_id": "t0", "origin": "builtin", "status": "ok", "score": .7, "utility": .7,
                  "semantic_fingerprint": "effective-original", "worker_started": True, "training_completed": True,
                  "candidate": {"family": "lightgbm", "params": {"num_leaves": 31}}}
        audit = {"status": "passed", "passed": True, "claims_checked": 1, "checks": [
            {"fact_id": "t0:score", "passed": True, "claimed_value": .7, "observed_value": .7}],
            "call": 1, "request_sha256": "request-hash", "observed_facts_sha256": catalogue_sha}
        child = {"trial_id": "t1", "origin": "llm", "status": "ok", "score": .72, "utility": .72,
                 "semantic_fingerprint": "effective-new", "worker_started": True, "training_completed": True,
                 "candidate": {"family": "lightgbm", "params": {"num_leaves": 15}, "parent_id": "t0",
                               "evidence_claims": [{"fact_id": "t0:score", "value": .7}]},
                 "evidence_audit": audit, "effective_parent_diff": {"semantic_change": True}}
        report = {"llm_usage": {"http_successful_calls": 1, "successful_calls": 1, "calls_attempted": 1}}
        events = [{"event": "request", "call": 1, "purpose": "planner", "request_sha256": "request-hash",
                   "evidence_summary": {"observed_facts": facts, "observed_facts_sha256": catalogue_sha,
                       "trial_evidence": [{"trial_id": "t0", "status": "ok", "score": .7, "utility": .7}]}},
                  {"event": "response", "call": 1, "status": "ok", "request_sha256": "request-hash",
                   "response_model": "provider-model", "response": '{"candidates":[{}]}'}]
        return report, [parent, child], events

    def test_semantic_identity_blocks_explicit_defaults_and_missing_identity(self):
        report, trials, events = self.evidence()
        self.assertTrue(benchmark.audit_llm(report, trials, events, "adaptive")["passed"])
        trials[1]["semantic_fingerprint"] = trials[0]["semantic_fingerprint"]
        # Raw params differ, but the executor reports the same executed recipe.
        result = benchmark.audit_llm(report, trials, events, "adaptive")
        self.assertFalse(result["gates"]["novel_llm_candidate_trained"])
        trials[1].pop("semantic_fingerprint")
        self.assertFalse(benchmark.audit_llm(report, trials, events, "adaptive")["gates"]["novel_llm_candidate_trained"])

    def test_a_trained_checked_claim_is_required_but_repair_is_allowed(self):
        report, trials, events = self.evidence()
        trials[1]["candidate"]["changed_component"] = "repair"
        result = benchmark.audit_llm(report, trials, events, "adaptive")
        self.assertTrue(result["passed"])
        self.assertEqual(result["verified_evidence_claims_trial_ids"], ["t1"])
        self.assertEqual(result["lineage"][0]["effective_parent_diff"], {"semantic_change": True})
        trials[1]["evidence_audit"]["checks"] = []
        self.assertFalse(benchmark.audit_llm(report, trials, events, "adaptive")["gates"]["verified_observed_fact_citations_trained"])

    def test_both_offline_modes_forbid_api_calls_and_anomaly_is_not_exempt(self):
        report, trials, events = self.evidence()
        for mode in ("previous_offline", "offline"):
            self.assertFalse(benchmark.audit_llm(report, trials, events, mode)["passed"])
            self.assertTrue(benchmark.audit_llm({"llm_usage": {}}, trials[:1], [], mode)["passed"])
        empty = benchmark.audit_llm({"task_type": "anomaly_detection", "llm_usage": {}}, [], [], "adaptive")
        self.assertFalse(empty["passed"])
        self.assertIn("verified_observed_fact_citations_trained", empty["gates"])

    def test_response_must_match_the_actual_request_hash_and_call(self):
        report, trials, events = self.evidence()
        events[1]["request_sha256"] = "hash-from-another-request"
        result = benchmark.audit_llm(report, trials, events, "adaptive")
        self.assertFalse(result["gates"]["responses_have_request_and_model_evidence"])
        self.assertEqual(result["real_responses"], 0)
        events[1]["request_sha256"] = events[0]["request_sha256"]
        events[1]["call"] = 2
        self.assertFalse(benchmark.audit_llm(report, trials, events, "adaptive")["passed"])

    def test_saved_passed_claim_must_match_actual_request_typed_value(self):
        for false_value in (.71, "0.7", True, None, float("nan")):
            report, trials, events = self.evidence()
            trials[1]["candidate"]["evidence_claims"][0]["value"] = false_value
            result = benchmark.audit_llm(report, trials, events, "adaptive")
            self.assertFalse(result["gates"]["verified_observed_fact_citations_trained"])
            self.assertFalse(result["gates"]["trained_fact_citations_match_exact_request"])
            self.assertEqual(result["trained_claim_replay"][0]["reason"], "claim_does_not_match_actual_request")
        report, trials, events = self.evidence()
        trials[1]["candidate"]["evidence_claims"][0]["value"] = .7000005
        self.assertTrue(benchmark.audit_llm(report, trials, events, "adaptive")["passed"])

    def test_catalogue_hash_and_exact_request_provenance_are_required(self):
        for field in ("call", "request_sha256", "observed_facts_sha256"):
            report, trials, events = self.evidence()
            trials[1]["evidence_audit"].pop(field)
            self.assertFalse(benchmark.audit_llm(report, trials, events, "adaptive")["passed"])
        report, trials, events = self.evidence()
        events[0]["evidence_summary"]["observed_facts"][0]["value"] = .9
        result = benchmark.audit_llm(report, trials, events, "adaptive")
        self.assertEqual(result["trained_claim_replay"][0]["reason"], "actual_request_catalog_hash_mismatch")

    def test_claims_cannot_use_a_fact_visible_only_in_another_request(self):
        report, trials, events = self.evidence()
        second_request, second_response = copy.deepcopy(events)
        second_request.update(call=2, request_sha256="second-request")
        second_response.update(call=2, request_sha256="second-request")
        facts = [{"fact_id": "t0:score", "value": .9}]
        catalogue_sha = benchmark.sha_text(json.dumps(facts, ensure_ascii=False, sort_keys=True,
                                                     separators=(",", ":"), allow_nan=False))
        second_request["evidence_summary"].update(observed_facts=facts, observed_facts_sha256=catalogue_sha)
        events += [second_request, second_response]
        trials[1]["evidence_audit"].update(call=2, request_sha256="second-request", observed_facts_sha256=catalogue_sha)
        result = benchmark.audit_llm(report, trials, events, "adaptive")
        self.assertFalse(result["passed"])
        self.assertEqual(result["trained_claim_replay"][0]["reason"], "claim_does_not_match_actual_request")

    def test_every_trained_candidate_is_replayed_not_just_one_valid_claim(self):
        report, trials, events = self.evidence()
        malformed = copy.deepcopy(trials[1])
        malformed["trial_id"] = "t2"
        malformed["candidate"]["evidence_claims"][0]["fact_id"] = "not-actually-sent"
        malformed["evidence_audit"]["checks"][0]["fact_id"] = "not-actually-sent"
        trials.append(malformed)
        result = benchmark.audit_llm(report, trials, events, "adaptive")
        self.assertTrue(result["gates"]["verified_observed_fact_citations_trained"])
        self.assertFalse(result["gates"]["trained_fact_citations_match_exact_request"])
        self.assertEqual(result["verified_evidence_claims_trial_ids"], ["t1"])
        self.assertFalse(result["passed"])


class V15FreezeTests(unittest.TestCase):
    def case(self, base, name="unseen", *, valid_labels=False):
        directory = base / "cases" / name
        data = directory / "data"
        data.mkdir(parents=True)
        metadata = {"name": name, "task_type": "anomaly_detection", "metric": "roc_auc", "target": None,
                    "id_columns": ["row_id"], "output_column": "anomaly_score", "positive_class": 1}
        benchmark.write_json(directory / "metadata.json", metadata)
        (directory / "task.md").write_text("Unsupervised anomaly detection. No target labels.")
        pd.DataFrame({"row_id": ["a", "b", "c"], "measurement": [1., 2., 3.]}).to_csv(data / "train.csv", index=False)
        pd.DataFrame({"row_id": ["d", "e"], "measurement": [4., 5.]}).to_csv(data / "test.csv", index=False)
        pd.DataFrame({"row_id": ["d", "e"], "anomaly_score": [0., 0.]}).to_csv(data / "sample_submission.csv", index=False)
        pd.DataFrame({"feature": ["row_id", "measurement"], "role": ["id", "feature"],
                      "dtype": ["string", "numeric"]}).to_csv(data / "data_dictionary.csv", index=False)
        evaluator = base / "evaluator" / f"{name}.npz"
        evaluator.parent.mkdir(exist_ok=True)
        if valid_labels:
            np.savez(evaluator, y_true=np.array([0, 1]), row_ids=np.array(["d", "e"]))
        else:
            evaluator.write_bytes(b"must not decode labels during freeze or readiness checks")
        return directory

    def freeze(self, base, cases):
        current, previous = base / "current.zip", base / "previous.zip"
        for path, value in ((current, "current"), (previous, "previous")):
            with zipfile.ZipFile(path, "w") as out:
                out.writestr("solution.py", "# " + value)
        reference_root, agent_root = base / "references", base / "agents"
        with contextlib.redirect_stdout(io.StringIO()):
            reference.freeze(Namespace(case=cases, archive=current, output_root=reference_root,
                                       seed=91, seconds=900, threads=4))
            args = Namespace(archive=current, previous_archive=previous,
                             reference_protocol=reference_root / "reference_protocol.json",
                             case=cases, output_root=agent_root, seconds=900, trials=24, threads=4,
                             memory_mb=8192, seed=91, llm_max_calls=8, llm_max_tokens=24000,
                             llm_context_chars=18000)
            with patch.dict(os.environ, {"OPENAI_MODEL": "model", "OPENAI_BASE_URL": "https://api.example/v1",
                                         "FRANKEN_LLM_PROVIDER_HEADERS": "none"}):
                benchmark.freeze(args)
        return agent_root / "protocol.json"

    def fake_agent_runs(self, path, protocol):
        for name in protocol["cases"]:
            for mode in benchmark.MODES:
                root = path.parent / "runs" / mode / name
                output = root / "task/submission.csv"
                output.parent.mkdir(parents=True)
                pd.DataFrame({"row_id": ["d", "e"], "anomaly_score": [.1, .9]}).to_csv(output, index=False)
                benchmark.write_json(root / "result.json", {"case": name, "mode": mode, "completed": True,
                    "protocol_sha256": benchmark.digest(path), "archive_sha256": benchmark.mode_archive(protocol, mode)[1],
                    "passed_pre_outer": True, "submission_sha256": benchmark.digest(output), "wall_seconds": 1.,
                    "llm_audit": {"changed_generated_feature_trained_trials": int(mode == "adaptive")},
                    "report": {"split_hash": "old-split" if mode == "previous_offline" else "current-split"}})

    def fake_reference_runs(self, protocol):
        path = Path(protocol["reference_protocol"])
        for name in protocol["cases"]:
            root = path.parent / name
            root.mkdir()
            np.savez(root / "predictions.npz", score=np.array([.1, .9]))
            receipt = {"completed": True, "protocol_sha256": protocol["reference_protocol_sha256"],
                       "prediction_sha256": benchmark.digest(root / "predictions.npz")}
            benchmark.write_json(root / "run_result.json", {"case": name, "completed": True,
                "protocol_sha256": protocol["reference_protocol_sha256"], "passed_pre_outer": True,
                "prediction_freeze": receipt})

    def test_freeze_three_modes_and_both_archive_and_plural_reference_hashes(self):
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            case = self.case(base)
            with patch("numpy.load", side_effect=AssertionError("Do not decode labels")):
                path = self.freeze(base, [case])
                protocol = benchmark.verify_protocol(path)
            self.assertEqual(protocol["modes"], ["previous_offline", "offline", "adaptive"])
            self.assertTrue(protocol["cases"]["unseen"]["llm_eligible"])
            self.assertIn("run_v15_references.py", protocol["reference_script_sha256"])
            self.assertEqual(benchmark.mode_archive(protocol, "previous_offline")[0], base / "previous.zip")
            self.assertEqual(benchmark.mode_archive(protocol, "adaptive")[0], base / "current.zip")
            (base / "previous.zip").write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "Previous release changed"):
                benchmark.verify_protocol(path)

    def test_reference_protocol_changes_are_detected(self):
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            path = self.freeze(base, [self.case(base)])
            reference_path = Path(benchmark.read_json(path)["reference_protocol"])
            reference_path.write_text(reference_path.read_text() + " ")
            with self.assertRaisesRegex(ValueError, "Reference protocol changed"):
                benchmark.verify_protocol(path)

    def test_current_release_and_frozen_reference_source_hashes_are_checked(self):
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            path = self.freeze(base, [self.case(base)])
            current = base / "current.zip"
            original = current.read_bytes()
            current.write_bytes(b"changed current release")
            with self.assertRaisesRegex(ValueError, "Release changed"):
                benchmark.verify_protocol(path)
            current.write_bytes(original)
            original_digest = benchmark.digest
            def changed_reference(source):
                return "different" if Path(source).name == "run_v15_references.py" else original_digest(source)
            with patch.object(benchmark, "digest", side_effect=changed_reference):
                with self.assertRaisesRegex(ValueError, "Reference dependency changed"):
                    benchmark.verify_protocol(path)

    def test_all_agent_modes_and_all_references_must_finish_before_any_label_load(self):
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            path = self.freeze(base, [self.case(base, "first"), self.case(base, "second")])
            protocol = benchmark.verify_protocol(path)
            with patch("numpy.load", side_effect=AssertionError("No outer labels before all runs")):
                with self.assertRaisesRegex(ValueError, "All modes and cases"):
                    benchmark.evaluate(Namespace(protocol=path))
                self.fake_agent_runs(path, protocol)
                with self.assertRaisesRegex(ValueError, "Every independent reference"):
                    benchmark.evaluate(Namespace(protocol=path))
                self.fake_reference_runs(protocol)
                (Path(protocol["reference_protocol"]).parent / "second/run_result.json").unlink()
                with self.assertRaisesRegex(ValueError, "Every independent reference.*second"):
                    benchmark.evaluate(Namespace(protocol=path))

    def test_current_pair_split_gate_does_not_require_previous_release_same_split(self):
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            path = self.freeze(base, [self.case(base, valid_labels=True)])
            protocol = benchmark.verify_protocol(path)
            self.fake_agent_runs(path, protocol)
            self.fake_reference_runs(protocol)
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(benchmark.evaluate(Namespace(protocol=path)), 0)
            result = benchmark.read_json(path.parent / "comparison.json")
            self.assertTrue(result["passed"])
            self.assertTrue(result["cases"][0]["same_inner_split"])
            self.assertFalse(result["cases"][0]["previous_inner_split_comparison_required"])
            self.assertEqual(result["cases"][0]["adaptive_minus_previous_offline"], 0.)

    def test_both_evaluators_require_all_twelve_agents_before_loading_labels(self):
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            path = self.freeze(base, [self.case(base, "case" + str(i)) for i in range(4)])
            protocol = benchmark.verify_protocol(path)
            reference_path = Path(protocol["reference_protocol"])
            self.fake_agent_runs(path, protocol)
            self.fake_reference_runs(protocol)
            (path.parent / "runs/adaptive/case3/result.json").unlink()
            with patch("numpy.load", side_effect=AssertionError("No labels before the twelfth run")):
                with self.assertRaisesRegex(ValueError, "All modes and cases.*adaptive/case3"):
                    benchmark.evaluate(Namespace(protocol=path))
                with self.assertRaisesRegex(ValueError, "All modes and cases.*adaptive/case3"):
                    reference.evaluate(Namespace(protocol=reference_path, agent_protocol=path))

    def test_both_evaluators_preflight_every_agent_prediction_before_first_labels(self):
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            path = self.freeze(base, [self.case(base, "first"), self.case(base, "last")])
            protocol = benchmark.verify_protocol(path)
            reference_path = Path(protocol["reference_protocol"])
            self.fake_agent_runs(path, protocol)
            self.fake_reference_runs(protocol)
            (path.parent / "runs/adaptive/last/task/submission.csv").write_text("changed prediction")
            with patch("numpy.load", side_effect=AssertionError("No labels before all prediction checks")):
                with self.assertRaisesRegex(ValueError, "Agent prediction missing or changed.*adaptive/last"):
                    benchmark.evaluate(Namespace(protocol=path))
                with self.assertRaisesRegex(ValueError, "Agent prediction missing or changed.*adaptive/last"):
                    reference.evaluate(Namespace(protocol=reference_path, agent_protocol=path))

    def test_reference_evaluator_preflights_last_reference_prediction_before_first_labels(self):
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            path = self.freeze(base, [self.case(base, "first"), self.case(base, "last")])
            protocol = benchmark.verify_protocol(path)
            reference_path = Path(protocol["reference_protocol"])
            self.fake_agent_runs(path, protocol)
            self.fake_reference_runs(protocol)
            (reference_path.parent / "last/predictions.npz").write_bytes(b"changed prediction")
            with patch("numpy.load", side_effect=AssertionError("No labels before all reference prediction checks")):
                with self.assertRaisesRegex(ValueError, "Reference prediction missing or changed.*last"):
                    reference.evaluate(Namespace(protocol=reference_path, agent_protocol=path))


if __name__ == "__main__":
    unittest.main()
