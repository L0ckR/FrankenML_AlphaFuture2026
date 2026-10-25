from pathlib import Path
import hashlib
import importlib.util
import json
import tempfile
import unittest

SPEC=importlib.util.spec_from_file_location("trace_export",Path(__file__).resolve().parents[1]/"scripts/export_frankenml_trace_v41_rev3.py")
MODULE=importlib.util.module_from_spec(SPEC); SPEC.loader.exec_module(MODULE)


class TraceExportTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory(); self.addCleanup(self.temp.cleanup)
        self.root=Path(self.temp.name); self.work=self.root/"work"; self.work.mkdir(); self.out=self.root/"trace"
    def lines(self,name,rows):
        (self.work/name).write_text("".join(json.dumps(row)+"\n" for row in rows))
    def snapshot(self,**kwargs):return MODULE.export_snapshot(self.work,self.out,**kwargs)
    def trace(self):return json.loads((self.out/"trace.json").read_text())

    def test_pre_fit_rejection_is_counted_separately_from_execution_failure(self):
        self.lines('events.jsonl',[{'event':'trial_rejected','wall_time':100.,'trial_id':'t003_1234abcd','status':'rejected'},
            {'event':'research_action_complete','wall_time':101.,'result':{'status':'rejected'}},
            {'event':'research_action_complete','wall_time':102.,'result':{'status':'error'}}])
        r=self.snapshot()
        self.assertEqual(r['counts']['quality_or_policy_rejection_events'],1)
        self.assertEqual(r['counts']['execution_failure_events'],1)
        self.assertEqual(r['counts']['fit_failure_events'],0)

    def test_secret_sentinels_never_exported(self):
        sentinel="SECRET_HEADER_PROMPT_RESPONSE_PREDICTIONS_123456"
        self.lines("events.jsonl",[{"event":"trial_complete","wall_time":100.,"elapsed_seconds":20.,"seconds":2.,
            "trial_id":"t003_1234abcd","status":"ok","family":"lightgbm","score":31.,
            "headers":{"authorization":sentinel},"prompt":sentinel,"predictions":[sentinel],"error":sentinel},
            {"event":sentinel,"wall_time":102.,"status":sentinel}])
        self.lines("llm_events.jsonl",[{"event":"request_context","time":98.,"call":1,"payload":{"system":sentinel},
            "payload_sha256":"a"*64},{"event":"response","time":99.,"call":1,"response":sentinel,
            "status":"ok","elapsed_seconds":1.,"request_sha256":"b"*64}])
        (self.work/"trials.json").write_text(json.dumps([{"trial_id":"t003_1234abcd","status":"ok","score":31.,
            "candidate":{"family":"lightgbm","hypothesis":sentinel,"feature_code":sentinel,"params":{"secret":sentinel}},
            "diagnostics":{"labels":sentinel},"execution":{"stderr_tail":sentinel}}]))
        (self.work/"research_results.json").write_text(json.dumps([{"status":"ok","error":sentinel,"payload":sentinel}]))
        self.snapshot()
        self.assertNotIn(sentinel,(self.out/"summary.json").read_text()+(self.out/"trace.json").read_text())
        self.assertNotIn("authorization",(self.out/"trace.json").read_text())

    def test_complete_lines_only_partial_is_pending(self):
        (self.work/"events.jsonl").write_bytes(b'{"event":"task_loaded","elapsed_seconds":1}\n{"event":"finished"')
        r=self.snapshot()
        self.assertEqual(r["source_snapshots"]["events.jsonl"]["complete_records"],1)
        self.assertTrue(r["source_snapshots"]["events.jsonl"]["trailing_partial_line_ignored"])
        self.assertEqual(r["metadata_export_status"],"ok")
        self.assertEqual(r["stages"]["llm_response"],"unavailable")

    def test_malformed_full_line_and_duplicate_key_are_anomalies_without_raw_text(self):
        (self.work/"events.jsonl").write_bytes(b'{SECRET bad}\n{"event":"task_loaded","event":"finished"}\n')
        r=self.snapshot(); self.assertEqual(len(r["anomalies"]),2)
        self.assertEqual(r["metadata_export_status"],"anomalies")
        self.assertNotIn("SECRET",json.dumps(r))

    def test_epoch_math_uses_measured_duration_not_estimate(self):
        self.lines("events.jsonl",[{"event":"task_loaded","wall_time":100.,"elapsed_seconds":0.},
            {"event":"trial_complete","wall_time":110.,"elapsed_seconds":10.,"seconds":4.,
             "required_seconds":900.,"time_allowance_seconds":800.,"trial_id":"t000_deadbeef"}])
        self.lines("llm_events.jsonl",[{"event":"request","time":105.,"call":1,"request_sha256":"a"*64},
            {"event":"response","time":108.,"call":1,"request_sha256":"a"*64,"status":"ok","elapsed_seconds":3.}])
        r=self.snapshot(); fit=next(e for e in self.trace()["traceEvents"] if e["name"]=="trial_complete")
        self.assertEqual((fit["ts"],fit["dur"]),(6_000_000.,4_000_000.))
        call=next(e for e in self.trace()["traceEvents"] if e["name"]=="llm_response")
        self.assertEqual((call["ts"],call["dur"]),(5_000_000.,3_000_000.))
        self.assertEqual(r["measured_wall_seconds"]["trial_wall_seconds"],4.)
        self.assertEqual(r["measured_wall_seconds"]["llm_elapsed_seconds"],3.)
        self.assertNotIn("required_seconds",json.dumps(self.trace()))

    def test_relative_clock_not_mixed_with_epoch(self):
        self.lines("events.jsonl",[{"event":"task_loaded","elapsed_seconds":2.},
            {"event":"trial_complete","elapsed_seconds":8.,"seconds":3.,"trial_id":"t000_deadbeef"}])
        self.lines("llm_events.jsonl",[{"event":"request","time":1000.,"call":1,"request_sha256":"a"*64}])
        r=self.snapshot();events=self.trace()["traceEvents"]
        self.assertEqual(next(e for e in events if e["name"]=="trial_complete")["ts"],5_000_000.)
        self.assertEqual({e["pid"] for e in events},{1,2})
        self.assertEqual(set(r["clock_domains"]),{"unix_wall","journal_relative_unaligned"})

    def test_missing_llm_time_is_anomaly_not_invented_start(self):
        self.lines("llm_events.jsonl",[{"event":"response","call":1,"status":"ok","elapsed_seconds":5.}])
        r=self.snapshot();self.assertEqual(self.trace()["traceEvents"],[])
        self.assertEqual(r["anomalies"][0]["kind"],"missing_timestamp")

    def test_request_pending_cannot_claim_end_to_end(self):
        self.lines("llm_events.jsonl",[{"event":"request","time":1.,"call":1,"request_sha256":"a"*64}])
        r=self.snapshot();self.assertEqual(r["counts"]["pending_calls"],1)
        self.assertFalse(r["full_e2e_verified"])
        self.assertEqual(r["stages"]["full_terminal_qualification"],"not_verified_by_trace")

    def test_numeric_trial_without_physical_flags_does_not_prove_fit(self):
        (self.work/"trials.json").write_text(json.dumps([{"trial_id":"t000_deadbeef","status":"ok","score":0.1,
            "candidate":{"family":"lightgbm"}}]))
        r=self.snapshot();self.assertEqual(r["counts"]["completed_physical_trials"],0)
        self.assertFalse(r["trial_metadata"][0]["completed_physical_fit_metadata"])

    def test_physical_flags_observed_but_not_quality_qualification(self):
        (self.work/"trials.json").write_text(json.dumps([{"trial_id":"t000_deadbeef","status":"ok","score":0.1,
            "candidate":{"family":"lightgbm"},"worker_started":True,"training_started":True,"training_completed":True,
            "execution":{"status":"ok","returncode":0}}]))
        r=self.snapshot();self.assertEqual(r["counts"]["completed_physical_trials"],1)
        self.assertFalse(r["full_e2e_verified"])

    def test_duplicate_shared_call_not_double_charged(self):
        row={"event":"response","time":10.,"call":1,"request_sha256":"a"*64,"status":"ok","elapsed_seconds":2.}
        self.lines("llm_events.jsonl",[row,row])
        r=self.snapshot();self.assertEqual(r["measured_wall_seconds"]["llm_elapsed_seconds"],2.)
        self.assertEqual(r["counts"]["responses_ok"],1)

    def test_returned_capacity_incomplete_is_not_completed_training(self):
        for metadata in ({"fit_capacity_complete":False},{"cooperative_deadline_reached":True},
                         {"members":[{"stop_reason":"deadline"}]}):
            with self.subTest(metadata=metadata):
                (self.work/"trials.json").write_text(json.dumps([{"trial_id":"t000_deadbeef","status":"ok",
                    "candidate":{"family":"lightgbm"},"worker_started":True,"training_started":True,"training_completed":True,
                    "execution":{"status":"ok","returncode":0},"metadata":metadata}]))
                r=self.snapshot();self.assertEqual(r["counts"]["completed_physical_trials"],0)
                self.assertEqual(r["counts"]["capacity_incomplete_trials"],1)
                self.assertEqual(r["trial_metadata"][0]["physical_fit_state"],"returned_capacity_incomplete")
                self.assertEqual(r["stages"]["physical_fit"],"capacity_incomplete")

    def test_terminal_llm_error_not_pending_and_response_dedup(self):
        for event,status,key in (("error","error","responses_error"),("cancelled","cancelled","responses_cancelled"),
                                 ("response","error","responses_error")):
            with self.subTest(event=event):
                request={"event":"request","time":1.,"call":1,"request_sha256":"a"*64}
                ended={"event":event,"time":2.,"call":1,"request_sha256":"a"*64,"status":status,"elapsed_seconds":1.}
                self.lines("llm_events.jsonl",[request,ended,ended]);r=self.snapshot()
                self.assertEqual(r["stages"]["llm_response"],"error_or_cancelled")
                self.assertEqual(r["counts"]["pending_calls"],0)
                self.assertEqual(r["counts"][key],1)

    def test_research_wall_span_is_measured_and_explicitly_inclusive(self):
        self.lines("events.jsonl",[{"event":"task_loaded","wall_time":100.,"elapsed_seconds":0.},
            {"event":"research_action_complete","wall_time":112.,"elapsed_seconds":12.,
             "result":{"trial_id":"research_0001","status":"ok","elapsed_seconds":7.,"estimated_seconds":999.,
                       "payload":"SECRET"}}])
        r=self.snapshot();span=next(x for x in self.trace()["traceEvents"] if x["name"]=="research_action_complete")
        self.assertEqual((span["ts"],span["dur"]),(5_000_000.,7_000_000.))
        self.assertEqual(r["measured_wall_seconds"]["research_action_wall_seconds_inclusive"],7.)
        self.assertIn("INCLUDE nested",r["scope"])
        self.assertNotIn("SECRET",json.dumps(self.trace()))

    def test_separate_chain_report_must_bind_current_snapshot(self):
        self.lines("llm_events.jsonl",[{"event":"response","time":2.,"call":1,"status":"ok"}])
        (self.work/"trials.json").write_text("[]")
        report={"schema":"v41_rev3_early_live_chain_observer_v1","archive_sha256":"a"*64,
            "status":"chain_observed","issues":[],"successful_numeric_feedback_cycles":1,
            "source_snapshot_sha256":{name:hashlib.sha256((self.work/name).read_bytes()).hexdigest() for name in ("trials.json","llm_events.jsonl")}}
        path=self.root/"chain.json";path.write_text(json.dumps(report))
        r=self.snapshot(chain_report=path)
        self.assertEqual(r["stages"]["numeric_feedback"],"early_chain_verified_by_separate_observer")
        self.assertFalse(r["full_e2e_verified"])
        (self.work/"trials.json").write_text("[{}]")
        r=self.snapshot(chain_report=path)
        self.assertEqual(r["stages"]["numeric_feedback"],"stale_or_unverified_observer_report")

    def test_owned_output_repeated_snapshot_and_other_files_untouched(self):
        self.out.mkdir(); (self.out/"unrelated.txt").write_text("keep")
        self.snapshot();self.snapshot()
        self.assertEqual((self.out/"unrelated.txt").read_text(),"keep")
        with self.assertRaises(ValueError): MODULE.export_snapshot(self.work,self.work/"nested")
        other=self.root/"other";other.mkdir()
        with self.assertRaises(ValueError): MODULE.export_snapshot(other,self.out)

    def test_unowned_trace_output_not_overwritten(self):
        self.out.mkdir();(self.out/"trace.json").write_text("keep")
        with self.assertRaises(ValueError): self.snapshot()
        self.assertEqual((self.out/"trace.json").read_text(),"keep")

    def test_metadata_symlink_cannot_open_other_artifact(self):
        secret=self.root/"forbidden_labels.json";secret.write_text("SECRET")
        (self.work/"trials.json").symlink_to(secret)
        r=self.snapshot();self.assertEqual(r["anomalies"][0]["kind"],"metadata_path_rejected")
        self.assertNotIn("SECRET",json.dumps(r))

    def test_bad_enum_types_and_nonfinite_numeric_fields_do_not_leak(self):
        self.assertEqual(MODULE.safe_fields({"status":{},"family":[],"trial_id":["secret"],"score":float("nan"),"call":True}),{})
        self.lines("events.jsonl",[{"event":[],"wall_time":0.},{"event":"trial_failed","elapsed_seconds":4.,"trial_id":[]}])
        r=self.snapshot();self.assertEqual(r["counts"]["execution_failure_events"],1)

    def test_policy_rejection_is_distinct_from_execution_failure(self):
        self.lines("events.jsonl",[{"event":"llm_proposals_rejected","elapsed_seconds":1.},
            {"event":"refit_publication_rejected","elapsed_seconds":2.},
            {"event":"trial_failed","elapsed_seconds":3.,"status":"timeout"}])
        r=self.snapshot();self.assertEqual(r["counts"]["execution_failure_events"],1)
        self.assertEqual(r["counts"]["quality_or_policy_rejection_events"],2)


if __name__=="__main__":unittest.main(verbosity=2)
