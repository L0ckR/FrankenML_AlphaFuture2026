"""No models/network. Controlled dummy subprocess tests validate signal ownership."""
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from unittest.mock import patch
import v41_rev7_monitor_safety as safety


class SafetyTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name)/'comparison';self.root.mkdir()
        self.plan={'host_namespace':safety.host()};self.digest='a'*64
        self.work=self.root/'runs/s20261028/v41/original_regression/task/frankenml_runs/run'
        self.work.mkdir(parents=True)
    def save(self,path,value):
        path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(value))
    def append(self,name,row,complete=True):
        with (self.work/name).open('a') as f:f.write(json.dumps(row)+('\n' if complete else ''))
    def test_low_quality_and_guard_rejection_never_stop(self):
        for row in [{'event':'trial_complete','score':999,'status':'ok'},
                    {'event':'proposal_rejected','reason':'duplicate'},
                    {'event':'proposal_rejection_feedback','reason':'invalid_semantics'},
                    {'event':'decision','state':'rejected'},
                    {'event':'request','status':'pending'}]:
            for src in ['events.jsonl','llm_events.jsonl']:self.assertIsNone(safety.failure(row,src))
    def test_all_request_and_context_failures_stop(self):
        for row in [{'event':'response','status':'error'},{'event':'request_outcome','status':'timeout'},
                    {'event':'parse_error'},{'event':'validation_error'},{'event':'error'},
                    {'event':'context_integrity_rejected'},{'event':'context_budget_rejected'}]:
            self.assertIsNotNone(safety.failure(row,'llm_events.jsonl'))
    def test_any_recorded_worker_failure_stops_without_posthoc_allowlist(self):
        for event in ['trial_failed','screen_fit_failed']:
            for status in ['error','failed','timeout','cancelled',None]:
                self.assertEqual(safety.failure({'event':event,'status':status},'events.jsonl')['code'],'worker_execution_failure')
    def test_exact_schema_and_batch_rejections_are_fatal_but_semantics_and_duplicates_are_normal(self):
        for reason in safety.PLANNER_CONTRACT_REJECTIONS:
            for event in ('proposal_rejected','proposal_rejection_feedback'):
                found=safety.failure({'event':event,'reason':reason,'error':'secret detail'},'llm_events.jsonl')
                self.assertEqual(found['code'],'planner_contract_rejection')
                self.assertNotIn('secret detail',json.dumps(found))
        for reason in ('builtin_duplicate','duplicate','incompatible_recipe_semantics','research_followup_budget',
                       'codegen_followup_budget','preflight_unavailable','negative_paired_gain'):
            self.assertIsNone(safety.failure({'event':'proposal_rejected','reason':reason},'llm_events.jsonl'))

    def test_actual_live_preflight_unknown_fact_is_fatal_without_model_quality_judgment(self):
        repo=Path(__file__).resolve().parents[1]
        receipt=json.loads((repo/'versions/v41_rev2_contract/validation/live_contract_001/v40_reg_ensemble/receipt.json').read_text())
        self.assertFalse(receipt['passed'])
        for rejection in receipt['rejections']:
            self.assertEqual(rejection['reason'],'ungrounded_evidence')
            row={'event':'proposal_rejection_feedback',**rejection}
            found=safety.failure(row,'llm_events.jsonl')
            self.assertEqual(found['code'],'planner_contract_rejection')
            self.assertEqual(found['reason'],'ungrounded_evidence')
            self.assertNotIn('citation_feedback',found)

    def test_real_stopped_rev1_schema_and_count_events_are_detected_without_calls_or_fits(self):
        repo=Path(__file__).resolve().parents[1]
        parents=repo/'experiments/v41_rev1_three_hour_20261024/comparison_three_hour/runs/s20261028/v41/original_regression/task/frankenml_runs'
        logs=list(parents.glob('*/llm_events.jsonl'));self.assertEqual(len(logs),1)
        found=[]
        for line in logs[0].read_text().splitlines():
            row=json.loads(line)
            if row.get('event') in ('proposal_rejected','proposal_rejection_feedback'):
                result=safety.failure(row,'llm_events.jsonl')
                if result:found.append(result)
        self.assertIn('feature_request_schema',{x['reason'] for x in found})
        self.assertIn('planner_batch_budget',{x['reason'] for x in found})

    def test_research_error_stops_but_measured_rejection_is_normal(self):
        for status in ['error','failed','timeout','cancelled']:
            self.assertEqual(safety.failure({'event':'research_action_complete','result':{'status':status}},'events.jsonl')['code'],'research_execution_failure')
        for status in ['rejected','ineligible','ok']:
            self.assertIsNone(safety.failure({'event':'research_action_complete','result':{'status':status}},'events.jsonl'))
    def test_failure_metadata_never_copies_raw_secrets(self):
        x=safety.failure({'event':'response','status':'error','error':'SECRET','headers':'SECRET','call':7,'purpose':'planner'},'llm_events.jsonl')
        self.assertNotIn('SECRET',json.dumps(x));self.assertEqual(x['call'],7)
    def semantic_marker(self,**updates):
        marker={'call':12,'purpose':'planner','request_sha256':'a'*64,'request_bound':True,
            'stage':'parser','category':'semantic_admission','reason':'feature_request_schema',
            'automatic_retry':False,'proposal_index':0,'proposal_sha256':'b'*64,'error_sha256':'c'*64}
        marker.update(updates)
        return {'event':'semantic_admission_failure','failure':marker,'error':'SECRET RAW DETAIL',
            'quality_measured':False,'transport_outcome_modified':False}
    def test_semantic_failure_is_fatal_with_only_allowlisted_metadata(self):
        for purpose,stage,reason in [('planner','parser','feature_request_schema'),
                ('planner','queue','invalid_candidate'),('review','review','review_evidence_invalid'),
                ('feature_code_repair','code_validation','feature_ast_validation')]:
            found=safety.failure(self.semantic_marker(purpose=purpose,stage=stage,reason=reason),'llm_events.jsonl')
            self.assertEqual(found['code'],'semantic_admission_failure');self.assertEqual(found['call'],12)
            self.assertEqual(found['purpose'],purpose);self.assertEqual(found['stage'],stage)
            self.assertNotIn('SECRET',json.dumps(found));self.assertNotIn('error',found)
            self.assertIsNone(safety.failure(self.semantic_marker(),'events.jsonl'))
    def test_malformed_or_unbound_marker_fails_closed_without_echoing_fields(self):
        for change in ({'call':True},{'request_bound':False},{'request_sha256':'SECRET'},
                       {'purpose':'SECRET'},{'reason':'SECRET'},{'automatic_retry':True}):
            result=safety.failure(self.semantic_marker(**change),'llm_events.jsonl')
            self.assertEqual(result['code'],'semantic_failure_marker_invalid')
            self.assertNotIn('SECRET',json.dumps(result))
        row=self.semantic_marker();row['failure']=None
        self.assertEqual(safety.failure(row,'llm_events.jsonl')['code'],'semantic_failure_marker_invalid')
    def test_semantic_scanner_binds_completed_request_across_incremental_polls(self):
        scanner=safety.Scanner(self.root)
        self.append('llm_events.jsonl',{'event':'request','call':12,'purpose':'planner','request_sha256':'a'*64})
        self.assertEqual(scanner.scan(),[])
        self.append('llm_events.jsonl',{'event':'response','call':12,'purpose':'planner','request_sha256':'a'*64,'status':'ok'})
        self.assertEqual(scanner.scan(),[])
        self.append('llm_events.jsonl',self.semantic_marker(),complete=False)
        self.assertEqual(scanner.scan(),[])
        with (self.work/'llm_events.jsonl').open('a') as f:f.write('\n')
        found=scanner.scan();self.assertEqual(len(found),1)
        self.assertEqual(found[0]['code'],'semantic_admission_failure')
        self.assertEqual(scanner.scan(),[])
    def test_semantic_scanner_missing_or_wrong_prior_response_is_provenance_failure(self):
        for case in ('none','wrong_request','wrong_response','duplicate_request'):
            path=self.work/'llm_events.jsonl'
            if path.exists():path.unlink()
            scanner=safety.Scanner(self.root)
            if case!='none':
                req={'event':'request','call':12,'purpose':'planner','request_sha256':'a'*64}
                self.append('llm_events.jsonl',{**req,'request_sha256':'b'*64} if case=='wrong_request' else req)
                if case=='duplicate_request':self.append('llm_events.jsonl',req)
                self.append('llm_events.jsonl',{'event':'response','call':12,'purpose':'planner',
                    'request_sha256':'b'*64 if case=='wrong_response' else 'a'*64,'status':'ok'})
            self.append('llm_events.jsonl',self.semantic_marker())
            result=scanner.scan()
            self.assertEqual(len(result),1);self.assertEqual(result[0]['code'],'semantic_failure_marker_provenance_invalid')
    def test_semantic_reason_set_matches_exact_rev13_producer(self):
        import ast,zipfile
        archive=Path(__file__).resolve().parents[1]/'submissions/frankenml_solution_v41_rev13_parent_contract_candidate_flat.zip'
        self.assertEqual(hashlib.sha256(archive.read_bytes()).hexdigest(),'6513fe4e2b78b95da0e7140be57b6092a535e871a7093eb5628eb6d8d91fe179')
        with zipfile.ZipFile(archive) as z:tree=ast.parse(z.read('frankenml_llm.py'))
        value=next(n.value for n in tree.body if isinstance(n,ast.Assign)
            and any(isinstance(t,ast.Name) and t.id=='_FATAL_ADMISSION_REASONS' for t in n.targets))
        self.assertEqual(safety.SEMANTIC_ADMISSION_REASONS,frozenset(ast.literal_eval(value.args[0])))
    def test_new_lines_read_once_and_partial_is_pending(self):
        sc=safety.Scanner(self.root);self.append('llm_events.jsonl',{'event':'response','status':'error'},False)
        self.assertEqual(sc.scan(),[])
        with (self.work/'llm_events.jsonl').open('a') as f:f.write('\n')
        rows=sc.scan();self.assertEqual(len(rows),1);self.assertEqual(rows[0]['byte_offset'],0)
        self.assertEqual(sc.scan(),[])
    def test_complete_corrupt_json_is_fatal_with_only_hash(self):
        (self.work/'events.jsonl').write_text('SECRET{\n')
        x=safety.Scanner(self.root).scan()[0]
        self.assertEqual(x['code'],'malformed_complete_metadata');self.assertNotIn('SECRET',json.dumps(x))
    def test_nonfinite_or_duplicate_metadata_never_silently_passes(self):
        for raw in ('{"x":1,"x":2}','{"score":NaN}','{"score":1e999}'):
            with self.assertRaises(ValueError):safety.strict(raw)
    def test_replaced_metadata_and_symlink_rejected(self):
        self.append('events.jsonl',{'event':'trial_complete'});sc=safety.Scanner(self.root);sc.scan()
        (self.work/'events.jsonl').unlink();(self.work/'events.jsonl').symlink_to(self.root/'missing')
        # A broken link cannot be read; a real external destination is rejected.
        (self.root/'missing').write_text('{}\n')
        self.assertEqual(sc.scan()[0]['code'],'metadata_path_escapes_run')
    def test_truncated_metadata_is_fatal(self):
        self.append('events.jsonl',{'event':'trial_complete'});sc=safety.Scanner(self.root);sc.scan()
        (self.work/'events.jsonl').write_text('')
        self.assertEqual(sc.scan()[0]['code'],'metadata_replaced_or_truncated')
    def test_foreign_registration_cannot_authorize_signal(self):
        self.save(self.root/'detached_launch_000.json',{'plan_sha256':'wrong','host_namespace':safety.host(),'process':{'pid':123,'start_ticks':'1'}})
        owned=safety.OwnedRun(self.root,self.plan,self.digest)
        with patch.object(safety.os,'kill') as kill:
            with self.assertRaisesRegex(ValueError,'registration_plan'):owned.refresh()
            kill.assert_not_called()
    def test_host_mismatch_rejected(self):
        with self.assertRaisesRegex(ValueError,'host_namespace'):
            safety.OwnedRun(self.root,{'host_namespace':{'boot_id':'other','pid_namespace':'other'}},self.digest)
    def test_pid_reuse_never_signalled(self):
        owned=safety.OwnedRun(self.root,self.plan,self.digest)
        expected={'pid':999999,'start_ticks':'1','boot_id':safety.host()['boot_id'],'namespace':safety.host()['pid_namespace']}
        owned.known[999999]=expected
        with patch.object(safety.os,'pidfd_open',return_value=77) as opened, \
             patch.object(safety,'process',return_value={**expected,'start_ticks':'2'}), \
             patch.object(safety.signal,'pidfd_send_signal') as send, patch.object(safety.os,'close') as close:
            self.assertFalse(owned.signal(999999,signal.SIGKILL));send.assert_not_called()
            opened.assert_called_once_with(999999,0);close.assert_called_once_with(77)
    def test_exact_identity_is_signalled_only_through_open_pidfd(self):
        owned=safety.OwnedRun(self.root,self.plan,self.digest)
        expected={'pid':999999,'start_ticks':'1','boot_id':safety.host()['boot_id'],'namespace':safety.host()['pid_namespace']}
        owned.known[999999]=expected
        with patch.object(safety.os,'pidfd_open',return_value=77), \
             patch.object(safety,'process',return_value={**expected,'state':'S'}), \
             patch.object(safety.signal,'pidfd_send_signal') as send, patch.object(safety.os,'close') as close:
            self.assertTrue(owned.signal(999999,signal.SIGKILL))
            send.assert_called_once_with(77,signal.SIGKILL,None,0);close.assert_called_once_with(77)
    def test_boot_and_namespace_rechecked_before_every_signal(self):
        owned=safety.OwnedRun(self.root,self.plan,self.digest)
        with patch.object(safety,'host',return_value={'boot_id':'other','pid_namespace':'other'}),patch.object(safety.os,'kill') as kill:
            with self.assertRaisesRegex(ValueError,'namespace_changed'):owned.signal(999999,signal.SIGKILL)
            kill.assert_not_called()
    def test_no_registered_roots_prevents_any_signal(self):
        out=Path(self.tmp.name)/'live_tracing';out.mkdir();owned=safety.OwnedRun(self.root,self.plan,self.digest)
        with patch.object(safety.os,'kill') as kill:
            with self.assertRaisesRegex(ValueError,'no_verified_registered'):owned.stop(out,[{'code':'fixture'}])
            kill.assert_not_called()
    def test_controlled_dummy_process_exact_identity_is_retired(self):
        child=subprocess.Popen([sys.executable,'-c','import time; time.sleep(30)'],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
        self.addCleanup(lambda: child.poll() is None and child.kill())
        observed=safety.process(child.pid);identity={k:observed[k] for k in ('pid','start_ticks')}
        self.save(self.root/'detached_launch_000.json',{'plan_sha256':self.digest,'host_namespace':safety.host(),'process':identity})
        reaper=threading.Thread(target=child.wait);reaper.start()
        out=Path(self.tmp.name)/'live_tracing';out.mkdir()
        result=safety.OwnedRun(self.root,self.plan,self.digest).stop(out,[{'code':'synthetic_failure'}])
        reaper.join(2)
        self.assertTrue(result['all_owned_processes_retired']);self.assertTrue(result['ownership_frozen'])
        self.assertEqual(result['remaining'],[]);self.assertEqual({s['pid'] for s in result['signals']},{child.pid})
        self.assertFalse(result['receipts_modified'])
    def test_armed_monitor_retires_only_registered_dummy_on_new_schema_error(self):
        child=subprocess.Popen([sys.executable,'-c','import time; time.sleep(30)'],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
        self.addCleanup(lambda: child.poll() is None and child.kill())
        observed=safety.process(child.pid)
        self.save(self.root/'detached_launch_000.json',{'plan_sha256':self.digest,'host_namespace':safety.host(),
            'process':{k:observed[k] for k in ('pid','start_ticks')}})
        reaper=threading.Thread(target=child.wait);reaper.start()
        out=Path(self.tmp.name)/'live_tracing';out.mkdir()
        monitor=safety.Monitor(self.root,self.plan,self.digest,out,self.save,10.)
        monitor.start();self.assertTrue((out/'armed.json').is_file())
        self.append('llm_events.jsonl',{'event':'response','status':'error','call':1})
        self.assertTrue(monitor.failed.wait(3.));monitor.close();reaper.join(2)
        receipt=json.loads((out/'fail_stop_retired.json').read_text())
        self.assertTrue(receipt['all_owned_processes_retired']);self.assertEqual(receipt['remaining'],[])
        self.assertEqual({r['pid'] for r in receipt['signals']},{child.pid})
    def test_failed_probe_without_dispatch_never_infers_a_process_to_kill(self):
        out=Path(self.tmp.name)/'live_tracing';out.mkdir()
        self.save(self.root/'launch_failed.json',{'plan_sha256':self.digest,'status':'FAIL'})
        monitor=safety.Monitor(self.root,self.plan,self.digest,out,self.save,10.)
        with patch.object(safety.signal,'pidfd_send_signal') as send:
            monitor.run();send.assert_not_called()
        self.assertTrue(monitor.failed.is_set())
        self.assertEqual(json.loads((out/'fail_stop_retired.json').read_text())['reason'],'not_dispatched')



class ChainSafetyTests(unittest.TestCase):
    save=SafetyTests.save
    append=SafetyTests.append
    # Inherited ownership tests also exercise the revision's actual safety class.
    def setUp(self):
        SafetyTests.setUp(self)
        self.out=self.root.parent/'live_tracing';self.out.mkdir()
        self.case='original_regression';self.directory=self.out/self.case;self.directory.mkdir()
        scripts=Path(safety.__file__).resolve().parent
        self.sources={str(scripts/name):hashlib.sha256((scripts/name).read_bytes()).hexdigest()
            for name in ('observe_v41_rev6_early_chain.py','audit_v41_rev12_tools_v2.py')}
        self.plan.update(archives={'v41':{'sha256':'b'*64}},dependency_sha256=self.sources)
        self.scanner=safety.ChainScanner(self.root,self.plan,self.digest,self.out)
    def publish(self,status='pending',issues=None,mutate=None):
        report={'schema':'v41_rev6_early_live_chain_observer_v1','archive_sha256':'b'*64,
            'workdir':str(self.work),'status':status,'issues':issues or [],'api_calls':0,'fits':0,'external_data_read':False}
        reports=self.directory/'chain_reports';reports.mkdir(exist_ok=True)
        p=reports/(str(len(list(reports.glob('*.json'))))+'.json');self.save(p,report)
        binding={'schema':'v41_rev6_chain_binding_v1','protocol_sha256':self.digest,
            'archive_sha256':'b'*64,'case':self.case,'workdir':str(self.work),'source_sha256':self.sources,
            'report':{'path':str(p),'sha256':hashlib.sha256(p.read_bytes()).hexdigest()}}
        if mutate: mutate(binding,p)
        self.save(self.directory/'chain_binding.json',binding)
    def test_pending_and_completed_without_issues_are_nonfatal(self):
        for status in ('pending','chain_observed'):
            self.publish(status);self.assertEqual(self.scanner.scan(),[])
    def test_provenance_issue_stops_even_when_report_status_says_pending(self):
        self.publish('pending',[{'reason':'ordinary_proposal_intent_mismatch'}])
        self.assertEqual(self.scanner.scan()[0]['code'],'early_chain_integrity_failure')
    def test_needs_review_is_fatal_without_error_event(self):
        self.publish('needs_review')
        self.assertEqual(self.scanner.scan()[0]['code'],'early_chain_integrity_failure')
    def test_foreign_protocol_archive_and_source_are_rejected(self):
        for field in ('protocol_sha256','archive_sha256','source_sha256','workdir'):
            with self.subTest(field=field):
                self.publish(mutate=lambda b,p:b.update({field:'other'}))
                self.assertEqual(self.scanner.scan()[0]['code'],'early_chain_binding_invalid')
    def test_changed_report_and_external_report_are_rejected(self):
        self.publish(mutate=lambda b,p:p.write_text('{}'))
        self.assertEqual(self.scanner.scan()[0]['code'],'early_chain_binding_invalid')
        self.publish(mutate=lambda b,p:b['report'].update(path='/tmp/unrelated-chain.json'))
        self.assertEqual(self.scanner.scan()[0]['code'],'early_chain_binding_invalid')
    def test_snapshot_may_precede_new_live_metadata_and_read_once(self):
        self.publish();self.append('events.jsonl',{'event':'trial_complete'})
        self.assertEqual(self.scanner.scan(),[])
        with patch.object(safety,'strict',side_effect=AssertionError('unchanged envelope must not be reparsed')):
            self.assertEqual(self.scanner.scan(),[])
    def test_bound_chain_issue_retires_only_registered_dummy(self):
        child=subprocess.Popen([sys.executable,'-c','import time; time.sleep(30)'],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
        self.addCleanup(lambda:child.poll() is None and child.kill())
        observed=safety.process(child.pid)
        self.save(self.root/'detached_launch_000.json',{'plan_sha256':self.digest,'host_namespace':safety.host(),
            'process':{k:observed[k] for k in ('pid','start_ticks')}})
        reaper=threading.Thread(target=child.wait);reaper.start()
        monitor=safety.Monitor(self.root,self.plan,self.digest,self.out,self.save,10.)
        monitor.start();self.publish('needs_review',[{'reason':'synthetic_integrity_failure'}])
        self.assertTrue(monitor.failed.wait(3));monitor.close();reaper.join(2)
        receipt=json.loads((self.out/'fail_stop_retired.json').read_text())
        self.assertTrue(receipt['all_owned_processes_retired'])
        self.assertEqual({row['pid'] for row in receipt['signals']},{child.pid})

if __name__=='__main__':unittest.main()
