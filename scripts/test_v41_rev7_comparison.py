"""Offline orchestration metadata tests; no API, fits, process launch or signals."""
import ast
import copy
import hashlib
import importlib.util
import json
import os
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch
import zipfile

import run_v41_rev7_comparison as runner
import probe_v41_rev7_provider as probe
import observe_v41_rev7_early_chain as observer


class BlueprintTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(); self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.archive_path = runner.ROOT / 'submissions/frankenml_solution_v41_rev13_parent_contract_candidate_flat.zip'
        with zipfile.ZipFile(self.archive_path) as z:
            self.archive = {'path': str(self.archive_path), 'sha256': runner.sha(self.archive_path),
                'source_files': {name: hashlib.sha256(z.read(name)).hexdigest() for name in z.namelist()}}

    def test_fixed_two_tasks_disjoint_pools_and_full_budget(self):
        self.assertEqual(len(runner.schedule()), 2)
        a,b=runner.schedule(); self.assertFalse(set(a['cpus']) & set(b['cpus']))
        self.assertEqual(runner.OUTER_WALL_SECONDS,10800);self.assertEqual(runner.AUDIT_GRACE_SECONDS,300)
        self.assertEqual(runner.SETTINGS['seconds'],10620)
        self.assertEqual(runner.design()['model_revision'],'v41_rev13')
        self.assertEqual(runner.design()['orchestration_revision'],'v41_rev7')

    def test_exact_archive_qualifier_and_probe(self):
        self.assertEqual(self.archive['sha256'],runner.CANDIDATE_SHA256)
        self.assertEqual(runner.sha(runner.QUALIFIER_PATH),runner.QUALIFIER_SHA256)
        self.assertEqual(runner.sha(Path(probe.__file__)),runner.PROBE_SHA)
        self.assertEqual(probe.CANDIDATE_SHA,runner.CANDIDATE_SHA256)
        self.assertEqual(len(runner.QUALIFIER_CHECKS),19)
        self.assertEqual(observer.load_auditor().ARCHIVE_SHA256['v41'],runner.CANDIDATE_SHA256)

    def test_datafree_probe_body_exact_without_sdk_call(self):
        provider=probe.exact_provider(self.archive_path)
        body,sdk=probe.payload(provider,{'OPENAI_MODEL':'mimo-v2.6-flash',
            'OPENAI_BASE_URL':'https://opencode.ai/inference/go/openai/v1'})
        self.assertEqual(body,probe.NATIVE_BODY)
        self.assertEqual(sdk['extra_body'],{'thinking':{'type':'disabled'}})
        self.assertEqual(body['max_completion_tokens'],8192)

    def test_no_authorization_or_protocol_created(self):
        self.assertFalse(runner.USER_EXTENSION_PATH.exists())
        self.assertFalse((runner.PROTOCOL_OUTPUT/'comparison_plan.json').exists())
        with patch.object(runner,'helpers',side_effect=AssertionError('Must not reach runtime')):
            with self.assertRaisesRegex(ValueError,'Pending separate explicit authorization'):
                runner.freeze(SimpleNamespace(user_extension=None))

    def test_old_authorization_cannot_be_reused(self):
        with self.assertRaisesRegex(ValueError,'declared human authorization'):
            runner.validate_user_extension(runner.SEMANTIC_PREDECESSOR_PLAN.parent.parent/'user_extension_authorization.json',
                self.archive,{})

    def test_handwritten_plan_without_new_authorization_is_rejected_before_runtime(self):
        path=self.root/'draft.json';path.write_text(json.dumps(runner.design()))
        with patch.object(runner,'helpers',side_effect=AssertionError('Must not reach runtime')):
            with self.assertRaisesRegex(ValueError,'separately authorized wave'):
                runner.verify(path)

    def test_deadline_boundary_unchanged(self):
        stamp=runner.timestamp('2026-10-25T02:49:15.232960+00:00')
        self.assertTrue(runner.can_dispatch('2026-10-25T02:49:15.232960+00:00',now=stamp-11100))
        self.assertFalse(runner.can_dispatch('2026-10-25T02:49:15.232960+00:00',now=stamp-11099))

    def test_evaluation_selection_and_process_execution_ast_unchanged(self):
        def methods(path):
            return {node.name:ast.dump(node,include_attributes=False) for node in ast.parse(path.read_text()).body
                if isinstance(node,ast.FunctionDef)}
        old=methods(runner.HERE/'run_v41_rev6_comparison.py');new=methods(Path(runner.__file__))
        for key in ('completed','promotion','evaluate','attempt','suite','launch','wait_batch','retire_tree','terminal','dispatch_batches'):
            self.assertEqual(old[key],new[key],key)

    def test_previous_cancelled_series_hashes_are_exact(self):
        self.assertEqual(runner.sha(runner.SEMANTIC_PREDECESSOR_PLAN),runner.SEMANTIC_PREDECESSOR_PLAN_SHA)
        self.assertEqual(runner.sha(runner.SEMANTIC_PREDECESSOR_RUNNER),runner.SEMANTIC_PREDECESSOR_RUNNER_SHA)
        self.assertEqual(runner.sha(runner.SEMANTIC_INDEPENDENT_RETIREMENT),runner.SEMANTIC_INDEPENDENT_RETIREMENT_SHA)

    def retirement_old(self, active=None):
        def identity(pid):
            if active and pid==active['pid']:return active
            path=Path('/proc')/str(pid)/'stat'
            if not path.exists():return None
            fields=path.read_text().rsplit(')',1)[1].split()
            return {'pid':pid,'start_ticks':fields[19]}
        namespace={'boot_id':Path('/proc/sys/kernel/random/boot_id').read_text().strip(),
            'pid_namespace':os.readlink('/proc/self/ns/pid'),'pid1_comm':Path('/proc/1/comm').read_text().strip()}
        return SimpleNamespace(namespace_identity=lambda:namespace,legacy=lambda:SimpleNamespace(process_identity=identity))

    def test_exact_previous_retirement_covers_owned_and_watcher(self):
        with patch.object(runner,'atomic_cancelled_series_evidence',return_value=({},[],[])):
            _,processes,evidence=runner.semantic_cancelled_series_evidence(self.retirement_old())
        retired=runner.read(runner.SEMANTIC_STOP_ROOT/'fail_stop_retired.json')
        watcher=runner.read(runner.SEMANTIC_STOP_ROOT/'registration.json')['process']
        self.assertTrue(all({k:row[k] for k in ('pid','start_ticks')} in processes for row in [*retired['owned_processes'],watcher]))
        self.assertIn(runner.file_record(runner.SEMANTIC_INDEPENDENT_RETIREMENT),evidence)

    def test_one_active_cancelled_identity_blocks_future_wave(self):
        row=runner.read(runner.SEMANTIC_STOP_ROOT/'fail_stop_retired.json')['owned_processes'][-1]
        active={k:row[k] for k in ('pid','start_ticks')}
        with patch.object(runner,'atomic_cancelled_series_evidence',return_value=({},[],[])):
            with self.assertRaisesRegex(ValueError,'remains active'):
                runner.semantic_cancelled_series_evidence(self.retirement_old(active))

    def fixture(self):
        files=list(runner.VALIDATION_STAGE_PINS.values())
        value={'schema':'v41_rev7_prelaunch_stage_validation_v1','candidate_sha256':self.archive['sha256'],
            'source_sha256':self.archive['source_files'],'quality_claim':False,'full_run_qualified':False,
            'current_revision_live_calls':4,'physical_worker_fits':6,'full_refit_workers':2,'external_data_read':False,
            **copy.deepcopy(runner.VALIDATION_STAGE_PINS)}
        # These two temporary synthetic orchestration reports only exercise the
        # validator. They never become authoritative prelaunch evidence.
        for key,data in {
            'independent_review':{'status':'PASS_REVIEW','candidate_sha256':self.archive['sha256'],
                'source_sha256':{str(Path(runner.__file__)):runner.sha(runner.__file__)},'synthetic_fixture':True},
            'runner_contract':{'status':'PASS','candidate_sha256':self.archive['sha256'],
                'api_calls':0,'fits':0,'launches':0,'tests_failed':0,'tests_passed':1,
                'source_sha256':{str(Path(runner.__file__)):runner.sha(runner.__file__)},'synthetic_fixture':True},
        }.items():
            p=self.root/(key+'.json');p.write_text(json.dumps(data));value[key]=runner.file_record(p);files.append(value[key])
        value['checks']={key:True for key in (*runner.VALIDATION_STAGE_PINS,'independent_review','runner_contract')}
        value['evidence_files']=files
        path=self.root/'synthetic_manifest.json';path.write_text(json.dumps(value))
        return path,value

    def test_actual_bounded_proofs_validate_with_synthetic_orchestration_envelope(self):
        path,_=self.fixture();self.assertEqual(runner.validation_record(path,self.archive),runner.file_record(path))

    def test_no_quality_claim_or_old_fit_count_can_pass(self):
        path,value=self.fixture()
        for key,change in (('quality_claim',True),('full_run_qualified',True),('physical_worker_fits',4),
                           ('full_refit_workers',1),('current_revision_live_calls',2)):
            altered=copy.deepcopy(value);altered[key]=change;path.write_text(json.dumps(altered))
            with self.assertRaises(ValueError):runner.validation_record(path,self.archive)

    def test_missing_stage_or_relabeled_old_qualifier_fails(self):
        path,value=self.fixture()
        for key in runner.VALIDATION_STAGE_PINS:
            altered=copy.deepcopy(value);altered.pop(key);path.write_text(json.dumps(altered))
            with self.assertRaises(ValueError):runner.validation_record(path,self.archive)
        with self.assertRaises(ValueError):runner.qualifier_record(runner.HERE/'audit_v41_rev12_tools_v2.py',
            runner.sha(runner.HERE/'audit_v41_rev12_tools_v2.py'),{'v41':self.archive})

    def events(self):
        path=runner.ROOT/'versions/v41_rev13_parent_contract/validation/live_numeric_feedback_001/regression_measured_feedback/planner/llm_events.jsonl'
        return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]

    def contract(self,events):
        audit=observer.load_auditor()
        with audit.consumer_module().archive_modules(self.archive_path,runner.CANDIDATE_SHA256) as (_,planner):
            return observer.singleton_snapshot_contract(events,audit,planner)

    def test_no_request_is_pending(self):
        result=self.contract([]);self.assertTrue(result['passed']);self.assertEqual(result['status'],'pending')

    def test_trailing_request_before_context_is_pending(self):
        events=self.events();i=next(i for i,e in enumerate(events) if e.get('event')=='request')
        events=[e for e in events[:i+1] if e.get('event')!='request_context']
        result=self.contract(events);self.assertTrue(result['passed']);self.assertEqual(result['status'],'pending')
        self.assertEqual(result['deferred_calls'],[1])

    def test_request_and_context_without_response_is_valid_pending_work(self):
        events=[e for e in self.events() if e.get('event') in ('configuration','request','request_context')]
        result=self.contract(events);self.assertTrue(result['passed']);self.assertEqual(result['deferred_calls'],[])

    def test_received_reply_requires_context_and_singleton_receipt(self):
        events=self.events()
        for transform in (lambda rows:[e for e in rows if e.get('event')!='request_context'],
            lambda rows:[{k:v for k,v in e.items() if k!='planner_envelope'} if e.get('event')=='response' else e for e in rows]):
            result=self.contract(transform(copy.deepcopy(events)));self.assertFalse(result['passed'])

    def test_current_saved_real_reply_passes_without_any_new_call(self):
        result=self.contract(self.events());self.assertTrue(result['passed']);self.assertEqual(result['status'],'verified')

    def test_unknown_request_context_cannot_defer_an_earlier_orphan(self):
        events=self.events();request=next(e for e in events if e.get('event')=='request')
        minimal=[e for e in events if e.get('event')=='configuration']+[request,{**request,'call':2}]
        result=self.contract(minimal);self.assertFalse(result['passed'])

    def test_valid_fatal_latch_proof_still_requires_stop(self):
        events=[{'event':'request','call':1}, {'event':'request_context','call':1,'payload':{}},
                {'event':'response','call':1}]
        audit=SimpleNamespace(native_json_wire_audit=lambda *a,**k:{'passed':True,'errors':[],
            'atomic_planner_contract':{'terminal_failure':{'call':1,'category':'semantic_admission'}}})
        result=observer.singleton_snapshot_contract(events,audit,None)
        self.assertFalse(result['passed']);self.assertEqual(result['status'],'needs_review')

    def test_current_parent_capability_tampering_is_rejected(self):
        events=copy.deepcopy(self.events())
        context=next(e for e in events if e.get('event')=='request_context')
        context['payload']['response_constraints']['parent_capabilities']['parents']={}
        self.assertFalse(self.contract(events)['passed'])


if __name__=='__main__':unittest.main(verbosity=2)
