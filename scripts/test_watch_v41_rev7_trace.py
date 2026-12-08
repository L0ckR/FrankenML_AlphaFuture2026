"""Isolated metadata-only tests; no experiment, model or network is executed."""
from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

SOURCE = Path(__file__).with_name("watch_v41_rev7_trace.py")
spec = importlib.util.spec_from_file_location("watch_v41_under_test", SOURCE)
watch = importlib.util.module_from_spec(spec)
spec.loader.exec_module(watch)
TASKS = ("original_regression", "original_classification_shift")


class WatcherTests(unittest.TestCase):
    def test_semantic_failure_export_is_counted_without_raw_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);work=root/'work';work.mkdir()
            marker={'event':'semantic_admission_failure','time':1.,'error':'SECRET',
                    'failure':{'call':12,'purpose':'planner','request_sha256':'a'*64,
                               'error':'SECRET','reason':'arbitrary private detail'}}
            (work/'llm_events.jsonl').write_text(json.dumps(marker)+'\n')
            spec=importlib.util.spec_from_file_location('semantic_exporter',SOURCE.with_name('export_frankenml_trace_v41_rev7.py'))
            exporter=importlib.util.module_from_spec(spec);spec.loader.exec_module(exporter)
            summary=exporter.export_snapshot(work,root/'out')
            self.assertEqual(summary['counts']['semantic_admission_failure_events'],1)
            self.assertEqual(summary['counts']['execution_failure_events'],1)
            self.assertEqual(watch.export_state(summary)['trace_counts']['semantic_admission_failure_events'],1)
            self.assertNotIn('SECRET',json.dumps(summary))
            for p in (root/'out').glob('*.json'):
                self.assertNotIn('SECRET',p.read_text());self.assertNotIn('arbitrary private detail',p.read_text())

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.base = Path(self.temp.name)
        self.root = self.base / "comparison_three_hour"
        self.root.mkdir()
        self.protocol = self.root / "comparison_plan.json"
        self.archive = self.base / "candidate.zip"
        self.archive.write_bytes(b"synthetic archive fixture; no model source")
        self.protocol.write_text(json.dumps({"archives": {"v41": {
            "path": str(self.archive), "sha256": hashlib.sha256(self.archive.read_bytes()).hexdigest()}}}))
        self.output = self.base / "live_tracing"
        self.scripts = self.base / "scripts"
        self.scripts.mkdir()
        for filename in ("watch_v41_rev7_trace.py", "export_frankenml_trace_v41_rev7.py", "observe_v41_rev7_early_chain.py", "v41_rev7_monitor_safety_v2.py", "audit_v41_rev13_tools.py"):
            (self.scripts / filename).write_text("# synthetic source fixture\n")
        protocol=json.loads(self.protocol.read_text())
        protocol['dependency_sha256']={str(p.resolve()):hashlib.sha256(p.read_bytes()).hexdigest() for p in self.scripts.iterdir()}
        self.protocol.write_text(json.dumps(protocol))
        self.chain = {"status": "pending", "verified_real_fits": 0,
                      "successful_numeric_feedback_cycles": 0, "issues": []}
        self.exported = {"metadata_export_status": "ok", "anomalies": [],
                         "counts": {"execution_failure_events": 0, "pending_calls": 0},
                         "measured_wall_seconds": {"llm_elapsed_seconds": 1.25}}
        self.monitor = SimpleNamespace(start=Mock(), close=Mock(), failed=Mock(), active_count=0)
        self.monitor.failed.is_set.return_value=False
        self.safety = SimpleNamespace(Monitor=Mock(return_value=self.monitor))
        self.observer = SimpleNamespace(audit_chain=Mock(side_effect=lambda *args: dict(self.chain)))
        self.exporter = SimpleNamespace(export_snapshot=Mock(side_effect=self.export))

    def export(self, work, output, *, chain_report):
        self.assertTrue(output.is_relative_to(self.output))
        self.assertTrue(chain_report.is_relative_to(self.output))
        self.assertEqual(json.loads(chain_report.read_text()), self.chain)
        output.mkdir(parents=True, exist_ok=True)
        (output / "summary.json").write_text(json.dumps(self.exported))
        return self.exported

    def use_actual_exporter(self):
        spec = importlib.util.spec_from_file_location("metadata_exporter_under_test", SOURCE.with_name("export_frankenml_trace_v41_rev7.py"))
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        self.exporter = module

    def work(self, task=TASKS[0], name="run_001"):
        work = self.root / "runs" / "s20261028" / "v41" / task / "task" / "frankenml_runs" / name
        work.mkdir(parents=True)
        (work / "events.jsonl").write_text("")
        return work

    def run_main(self, *, output=None, interval="30", seconds="10", clock=None):
        argv = ["watch", "--protocol", str(self.protocol), "--output", str(output or self.output),
                "--interval", interval, "--max-seconds", seconds]
        load = lambda name, path: self.exporter if name == "local_trace_exporter" else self.safety if name == "local_fail_stop_safety" else self.observer
        with patch.object(watch, "__file__", str(self.scripts / "watch_v41_rev7_trace.py")), \
             patch.object(watch, "load", side_effect=load), \
             patch.object(watch, "identity", return_value={"pid": 1, "start_ticks": "1", "boot_id": "fixture", "namespace": "fixture"}), \
             patch.object(watch.time, "monotonic", side_effect=clock or [0, .001, 100]), \
             patch.object(watch.time, "sleep") as sleep, \
             patch("sys.argv", argv), \
             patch("subprocess.Popen", side_effect=AssertionError("Observer must never launch")), \
             patch("socket.socket", side_effect=AssertionError("Observer must never use network")):
            watch.main()
        return self.monitor.failed.wait

    def read(self, name="latest.json"):
        return json.loads((self.output / name).read_text())

    def test_waiting_is_pending_and_no_model_or_network(self):
        before = self.protocol.read_bytes()
        self.run_main()
        result = self.read()
        self.assertEqual(result["status"], "observing")
        self.assertTrue(all(x["status"] == "waiting_for_workdir" for x in result["cases"].values()))
        self.observer.audit_chain.assert_not_called()
        self.exporter.export_snapshot.assert_not_called()
        self.assertEqual(self.protocol.read_bytes(), before)
        self.assertEqual(self.read("observer_completed.json")["models_fitted"], 0)
        self.assertFalse(list(self.output.glob("review_*.json")))

    def test_export_only_receives_owned_output_paths(self):
        work = self.work()
        self.run_main()
        self.observer.audit_chain.assert_called_once_with(work, self.archive)
        self.exporter.export_snapshot.assert_called_once_with(
            work, self.output / TASKS[0] / "trace", chain_report=self.output / TASKS[0] / "chain.json")
        self.assertEqual(self.read()["cases"][TASKS[0]]["status"], "pending")

    def test_partial_json_is_pending_without_incident(self):
        self.work()
        self.observer.audit_chain.side_effect = json.JSONDecodeError("partial", "{", 1)
        self.run_main()
        result = self.read()
        self.assertEqual(result["cases"][TASKS[0]]["status"], "pending_snapshot")
        self.assertEqual(result["anomalies"], [])
        self.exporter.export_snapshot.assert_not_called()
        self.assertFalse(list(self.output.glob("review_*.json")))

    def test_integrity_exception_is_not_hidden_as_pending(self):
        self.work()
        self.observer.audit_chain.side_effect = ValueError("synthetic source hash mismatch")
        self.run_main()
        result = self.read()
        self.assertEqual(result["status"], "needs_review")
        self.assertEqual(result["anomalies"][0]["exception_type"], "ValueError")
        self.assertEqual(len(list(self.output.glob("review_*.json"))), 1)

    def test_chain_issue_records_incident_without_full_qualification(self):
        self.work()
        self.chain["issues"] = [{"code": "synthetic_invalid_ancestry"}]
        self.chain["status"] = "needs_review"
        self.run_main()
        result = self.read()
        self.assertEqual(result["anomalies"][0]["code"], "chain_needs_review")
        self.assertEqual(result["full_end_to_end_qualification"], "not_assessed_by_observer")

    def test_terminal_stops_without_sleep(self):
        for task in TASKS:
            receipt = self.root / "runs" / "s20261028" / "v41" / task / "harness_receipt.json"
            receipt.parent.mkdir(parents=True)
            receipt.write_text('{"status":"PASS"}')
        sleep = self.run_main()
        sleep.assert_not_called()
        self.assertEqual(self.read("observer_completed.json")["reason"], "terminal")
        self.assertEqual(self.read()["both_terminal_receipts_exist"], True)

    def test_cancellation_stops_without_sleep(self):
        (self.root / "observer_user_cancellation_retired_20261024.json").write_text('{"remaining":[]}')
        sleep = self.run_main()
        sleep.assert_not_called()
        self.assertEqual(self.read("observer_completed.json")["reason"], "cancelled")

    def test_tiny_deadline_completes_without_unbound_flags(self):
        self.run_main(seconds="0.001", clock=[0, .002])
        self.assertEqual(self.read("observer_completed.json")["iterations"], 0)
        self.assertEqual(self.read("observer_completed.json")["reason"], "observer_deadline")

    def test_output_overlaps_experiment_rejected(self):
        for output in (self.root / "observer", self.root, self.base):
            with self.subTest(output=output), self.assertRaisesRegex(ValueError, "overlap"):
                self.run_main(output=output)
        self.assertFalse((self.root / "observer").exists())

    def test_nonfinite_or_unbounded_durations_rejected(self):
        for interval, seconds in (("nan", "10"), ("inf", "10"), ("9", "10"), ("301", "10"),
                                  ("30", "nan"), ("30", "inf"), ("30", "0"), ("30", "12001")):
            with self.subTest(interval=interval, seconds=seconds), self.assertRaisesRegex(ValueError, "Bounded"):
                self.run_main(interval=interval, seconds=seconds)
        self.assertFalse(self.output.exists())

    def test_symlinked_workdir_escape_rejected(self):
        work = self.work()
        outside = self.base / "foreign_run"
        outside.mkdir()
        (outside / "events.jsonl").write_text("")
        (work.parent / "escaped").symlink_to(outside, target_is_directory=True)
        self.run_main()
        self.assertEqual(self.read()["anomalies"][0]["code"], "workdir_escapes_expected_parent")
        self.observer.audit_chain.assert_not_called()
        self.exporter.export_snapshot.assert_not_called()

    def test_ambiguous_workdir_never_guesses(self):
        self.work(name="a")
        self.work(name="b")
        self.run_main()
        self.assertEqual(self.read()["anomalies"][0]["code"], "ambiguous_workdir")
        self.observer.audit_chain.assert_not_called()

    def test_archive_change_rejected_before_outputs(self):
        self.archive.write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "Archive identity"):
            self.run_main()
        self.assertFalse(self.output.exists())

    def test_atomic_failure_preserves_old_snapshot(self):
        path = self.base / "snapshot.json"
        path.write_text('{"previous":true}')
        with self.assertRaises(ValueError):
            watch.atomic(path, {"bad": float("nan")})
        self.assertEqual(json.loads(path.read_text()), {"previous": True})
        self.assertFalse(list(self.base.glob(".snapshot-*")))

    def test_actual_exporter_malformed_complete_event_needs_review(self):
        work = self.work()
        (work / "events.jsonl").write_text('{bad complete json}\n')
        self.use_actual_exporter()
        self.run_main()
        result = self.read()
        self.assertEqual(result["status"], "needs_review")
        case = result["cases"][TASKS[0]]
        self.assertEqual(case["status"], "needs_review")
        self.assertEqual(case["metadata_export_status"], "anomalies")
        self.assertEqual(case["export_anomalies"], [{"source": "events.jsonl", "kind": "malformed_complete_jsonl_line", "line": 1}])
        self.assertEqual(result["anomalies"][0]["code"], "metadata_export_needs_review")

    def test_actual_exporter_quality_rejection_is_normal(self):
        work = self.work()
        (work / "events.jsonl").write_text(json.dumps({"event": "llm_proposals_rejected", "wall_time": 100., "reason": "quality_guard"}) + '\n')
        self.use_actual_exporter()
        self.run_main()
        result = self.read()
        self.assertEqual(result["status"], "observing")
        case = result["cases"][TASKS[0]]
        self.assertEqual(case["status"], "pending")
        self.assertEqual(case["trace_counts"]["quality_or_policy_rejection_events"], 1)
        self.assertEqual(case["trace_counts"]["execution_failure_events"], 0)
        self.assertEqual(result["anomalies"], [])

    def test_actual_exporter_execution_and_llm_failures_surface_without_stopping_run(self):
        work = self.work()
        (work / "events.jsonl").write_text(json.dumps({"event": "trial_failed", "wall_time": 100.}) + '\n')
        (work / "llm_events.jsonl").write_text(json.dumps({"event": "error", "time": 101., "call": 1, "elapsed_seconds": 1.5}) + '\n')
        self.use_actual_exporter()
        sleep = self.run_main()
        result = self.read()
        case = result["cases"][TASKS[0]]
        self.assertEqual(result["status"], "needs_review")
        self.assertEqual(case["trace_counts"]["execution_failure_events"], 1)
        self.assertEqual(case["trace_counts"]["responses_error"], 1)
        self.assertEqual(case["measured_wall_seconds"]["llm_elapsed_seconds"], 1.5)
        self.assertEqual(result["anomalies"][0]["code"], "execution_failure_observed")
        sleep.assert_called_once()
        self.assertEqual(self.read("observer_completed.json")["reason"], "observer_deadline")

    def test_actual_exporter_pending_request_is_normal(self):
        work = self.work()
        (work / "llm_events.jsonl").write_text(json.dumps({"event": "request", "time": 101., "call": 1}) + '\n')
        self.use_actual_exporter()
        self.run_main()
        result = self.read()
        self.assertEqual(result["status"], "observing")
        self.assertEqual(result["cases"][TASKS[0]]["trace_counts"]["pending_calls"], 1)
        self.assertEqual(result["anomalies"], [])

    def test_context_guards_surface_before_api_without_exposing_free_text(self):
        work = self.work()
        rows=[{'event':'context_integrity_rejected','time':100.,'purpose':'planner','error_type':'ValueError',
               'api_called':False,'error':'sensitive free text','payload':{'must_not_escape':True}},
              {'event':'context_budget_rejected','time':101.,'purpose':'review','api_called':False,
               'reason':'sensitive budget text','score':123.}]
        (work/'llm_events.jsonl').write_text(''.join(json.dumps(row)+'\n' for row in rows))
        self.use_actual_exporter()
        self.run_main()
        result=self.read();case=result['cases'][TASKS[0]]
        self.assertEqual(result['status'],'needs_review')
        self.assertEqual(case['trace_counts']['context_integrity_rejection_events'],1)
        self.assertEqual(case['trace_counts']['context_budget_rejection_events'],1)
        self.assertEqual(case['trace_counts']['execution_failure_events'],2)
        self.assertEqual(case['trace_counts']['requests'],0)
        trace=json.loads((self.output/TASKS[0]/'trace'/'trace.json').read_text())
        self.assertEqual(len(trace['traceEvents']),2)
        self.assertEqual(trace['traceEvents'][0]['args'],{'purpose':'planner','error_type':'ValueError',
            'api_called':False,'clock_domain':'unix_wall'})
        self.assertEqual(trace['traceEvents'][1]['args'],{'purpose':'review','api_called':False,'clock_domain':'unix_wall'})
        self.assertNotIn('sensitive',json.dumps(trace))
        self.assertNotIn('must_not_escape',json.dumps(trace))
        summary=json.loads((self.output/TASKS[0]/'trace'/'summary.json').read_text())
        self.assertEqual(summary['stages']['llm_response'],'context_rejected_before_api')

    def test_failed_call_counter_surfaces_and_measured_duration_preserved(self):
        self.work()
        self.exported["counts"]["failed_calls"] = 1
        self.run_main()
        case = self.read()["cases"][TASKS[0]]
        self.assertEqual(case["status"], "needs_review")
        self.assertEqual(case["trace_counts"]["failed_calls"], 1)
        self.assertEqual(case["measured_wall_seconds"]["llm_elapsed_seconds"], 1.25)

    def test_export_status_alone_requires_review(self):
        self.work()
        self.exported["metadata_export_status"] = "anomalies"
        self.run_main()
        self.assertEqual(self.read()["status"], "needs_review")

    def test_unknown_exporter_text_is_not_copied(self):
        self.work()
        self.exported["anomalies"] = [{"source": "arbitrary secret text", "kind": "arbitrary secret reason", "details": "do not copy"}]
        self.exported["counts"]["unexpected_free_text"] = "do not copy"
        self.run_main()
        result = self.read()
        self.assertEqual(result["status"], "needs_review")
        self.assertEqual(result["cases"][TASKS[0]]["export_anomalies"], [{"source": "unknown", "kind": "unknown"}])
        self.assertNotIn("arbitrary secret", json.dumps(result))
        self.assertNotIn("do not copy", json.dumps(result))

    def test_chain_binding_matches_immutable_report_and_plan_sources(self):
        work=self.work();self.run_main()
        binding=self.read(TASKS[0]+'/chain_binding.json')
        self.assertEqual(binding['protocol_sha256'],hashlib.sha256(self.protocol.read_bytes()).hexdigest())
        self.assertEqual(binding['workdir'],str(work))
        self.assertEqual(binding['case'],TASKS[0])
        report=Path(binding['report']['path'])
        self.assertEqual(binding['report']['sha256'],hashlib.sha256(report.read_bytes()).hexdigest())
        self.assertEqual(json.loads(report.read_text()),self.chain)
        self.assertEqual(len(binding['source_sha256']),2)

    def test_observer_exception_publishes_source_bound_failure_for_fast_monitor(self):
        work=self.work();self.observer.audit_chain.side_effect=ValueError('sensitive detail')
        self.run_main();binding=self.read(TASKS[0]+'/chain_binding.json')
        report=json.loads(Path(binding['report']['path']).read_text())
        self.assertEqual(report['status'],'needs_review')
        self.assertEqual(report['workdir'],str(work))
        self.assertEqual(report['issues'],[{'reason':'observer_exception','exception_type':'ValueError'}])
        self.assertNotIn('sensitive detail',json.dumps(report))

    def test_v41_exporter_only_accepts_matching_v41_chain_schema(self):
        work = self.work()
        (work / 'trials.json').write_text('[]')
        (work / 'llm_events.jsonl').write_text('')
        self.use_actual_exporter()
        hashes={name:hashlib.sha256((work/name).read_bytes()).hexdigest()
                for name in ('trials.json','llm_events.jsonl')}
        report=self.base/'chain.json'
        for schema,expected in (('v39_early_live_chain_observer_v1','stale_or_unverified_observer_report'),
                                ('v41_rev7_early_live_chain_observer_v1','early_chain_verified_by_separate_observer')):
            report.write_text(json.dumps({'schema':schema,'status':'chain_observed','issues':[],
                'successful_numeric_feedback_cycles':1,'archive_sha256':'a'*64,'source_snapshot_sha256':hashes}))
            result=self.exporter.export_snapshot(work,self.output,chain_report=report)
            self.assertEqual(result['early_chain_observer']['status'],expected)
            self.assertFalse(result['full_e2e_verified'])


if __name__ == "__main__":
    unittest.main(verbosity=2)
