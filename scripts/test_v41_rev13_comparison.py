"""Source/metadata preparation only; no constructors, provider or model calls."""
import ast
import copy
import json
import tempfile
import importlib.util
import os
from pathlib import Path
import socket
import subprocess
from types import SimpleNamespace
import unittest
from unittest.mock import patch

HERE=Path(__file__).resolve().parent
def load(name):
    spec=importlib.util.spec_from_file_location(name,HERE/(name+'.py'))
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module
h=load('v41_rev13_host_transition');p=load('v41_rev13_prerequisites');r=load('run_v41_rev13_comparison')


class SourcePreparationTests(unittest.TestCase):
    def setUp(self):
        for guard in (patch.object(socket.socket,'connect',side_effect=AssertionError('No network')),
                      patch.object(subprocess,'Popen',side_effect=AssertionError('No child execution')),
                      patch.object(os,'kill',side_effect=AssertionError('No signals'))):
            guard.start();self.addCleanup(guard.stop)

    def test_exact_host_bridge_retains_every_previous_clock_and_identity(self):
        current=h.host();value=h.expected_transition(current)
        previous,inherited,identities=h.historical_evidence(current)
        self.assertEqual(value['historical_identity_count'],605)
        self.assertEqual(value['original_clock'],{key:inherited[key] for key in h.CLOCK_KEYS})
        self.assertEqual(len({h.identity_key(row) for row in identities}),605)
        self.assertEqual(value['prior_bounded_current_host_identities'],11)
        self.assertEqual(value['canceled_current_host_identities'],88)
        self.assertEqual(value['last_used_authorization'],previous['user_extension']['record'])
        self.assertEqual(value['last_used_deadline_utc'],'2026-10-26T00:53:43.616599+00:00')
        self.assertTrue(value['no_new_wave_authorization'])
        self.assertEqual(value['fits'],0);self.assertEqual(value['api_calls'],0)

    def test_changed_boot_namespace_and_historical_proof_fail_closed(self):
        for key in ('boot_id','pid_namespace','pid1_comm'):
            with self.subTest(key=key),self.assertRaisesRegex(ValueError,'Exact current host'):
                h.expected_transition({**h.NEW_HOST,key:'unexpected'})
        pins=dict(h.PINS);pins[next(iter(pins))]='0'*64
        with patch.object(h,'PINS',pins),self.assertRaisesRegex(ValueError,'proof changed'):
            h.historical_evidence(h.host())

    def test_identity_checks_do_not_reinterpret_reused_pids(self):
        current=h.host();stat=Path('/proc/self/stat').read_text().rsplit(')',1)[1].split()
        row={'pid':os.getpid(),'start_ticks':stat[19],'boot_id':current['boot_id'],'namespace':current['pid_namespace']}
        self.assertTrue(h.current_identity_present(row,current))
        self.assertFalse(h.current_identity_present({**row,'start_ticks':str(int(row['start_ticks'])+1)},current))
        for wrong in ({**row,'boot_id':'wrong'},{**row,'namespace':'pid:[wrong]'},{**row,'pid':True}):
            with self.assertRaises(ValueError):h.current_identity_present(wrong,current)

    def test_constructor_reuse_requires_exact_source_and_unchanged_init(self):
        proof=p.constructor_equivalence();old=p.previous_plan()
        self.assertEqual(proof['changed_modules'],['frankenml_llm.py'])
        self.assertEqual(proof['unchanged_modules'],57)
        self.assertTrue(proof['planner_constructor_ast_identical'])
        self.assertEqual(proof['historical_contracts'],old['contracts_file'])
        self.assertEqual(proof['historical_preparation'],old['preparation'])
        self.assertEqual(proof['new_constructors'],0)
        self.assertEqual(proof['candidate_archive']['sha256'],p.CANDIDATE)

    def test_missing_current_bounded_proof_never_inherits_old_success(self):
        for field in ('FUNCTIONAL_SHA','RETIREMENT_SHA','AGGREGATE_REVIEW_SHA'):
            with self.subTest(field=field),patch.object(p,field,None),self.assertRaisesRegex(ValueError,'pending'):
                p.bounded_evidence()
        with patch.object(p,'FUNCTIONAL_SHA',None),self.assertRaisesRegex(ValueError,'pending'):
            p.expected_machine_budget(h.host())
        with patch.object(p,'SOURCE_REVIEW_SHA',None),self.assertRaisesRegex(ValueError,'pending'):
            p.constructor_equivalence()

    def test_no_preparation_function_creates_auth_protocol_or_actors(self):
        before=p.OUT.exists()
        with self.assertRaisesRegex(ValueError,'constructors are forbidden'):r.prepare(None)
        with self.assertRaisesRegex(ValueError,'Pending separate explicit authorization'):
            r.freeze(SimpleNamespace(user_extension=None))
        self.assertEqual(p.OUT.exists(),before)
        self.assertFalse(r.USER_EXTENSION_PATH.exists())
        self.assertFalse(r.PROTOCOL_OUTPUT.exists())
        self.assertFalse((p.OUT/'live_tracing').exists())

    def test_critical_runner_lifecycle_ast_is_unchanged(self):
        old=(HERE/'run_v41_rev12_comparison.py').read_text().replace('v41_rev12','v41_rev13').replace('audit_v41_rev17_tools.py','audit_v41_rev18_tools.py')
        def functions(text):
            return {n.name:ast.dump(n,include_attributes=False) for n in ast.parse(text).body if isinstance(n,ast.FunctionDef)}
        a,b=functions(old),functions((HERE/'run_v41_rev13_comparison.py').read_text())
        self.assertEqual(set(a),set(b))
        self.assertLessEqual({name for name in a if a[name]!=b[name]}, {'design','dependencies','validation_record'})
        for name in ('launch','suite','attempt','probe','validate_probe','completed','evaluate','promotion','ready',
            'require_monitor','dispatch_batches','terminal','wait_batch','abort_pending','validate_user_extension','effective_deadline'):
            self.assertEqual(a[name],b[name],name)

    def test_monitor_and_provider_wire_unchanged(self):
        for name in ('watch_v41_rev12_trace.py','v41_rev12_monitor_safety_v2.py','observe_v41_rev12_early_chain.py','export_frankenml_trace_v41_rev12.py'):
            expected=(HERE/name).read_text().replace('v41_rev12','v41_rev13').replace('audit_v41_rev17_tools.py','audit_v41_rev18_tools.py')
            self.assertEqual(expected,(HERE/name.replace('rev12','rev13')).read_text())
        expected=(HERE/'probe_v41_rev12_provider.py').read_text().replace('v41_rev12','v41_rev13').replace(
            '1976ce96782f9aaa23268a1ecf65fabbd81a8e381e050e84159806035b93ed16',p.CANDIDATE)
        self.assertEqual(expected,(HERE/'probe_v41_rev13_provider.py').read_text())
        self.assertEqual(r.sha(HERE/'probe_v41_rev13_provider.py'),r.PROBE_SHA)

    def test_exact_candidate_predecessor_and_all_nineteen_guards(self):
        self.assertEqual(r.CANDIDATE_SHA256,p.CANDIDATE)
        self.assertEqual(r.INTERRUPTED_PLAN,p.PREVIOUS/'comparison_three_hour/comparison_plan.json')
        self.assertEqual(r.QUALIFIER_PATH,HERE/'audit_v41_rev18_tools.py')
        self.assertEqual(r.sha(r.QUALIFIER_PATH),r.QUALIFIER_SHA256)
        self.assertEqual(len(r.QUALIFIER_CHECKS),19)
        self.assertEqual(r.OUTER_WALL_SECONDS,10800);self.assertEqual(r.SETTINGS['seconds'],10620)
        self.assertEqual(r.PROMOTION['target_rmse_raw'],.30);self.assertEqual(r.PROMOTION['target_macro_f1'],.68)
        self.assertTrue(r.PROMOTION['all_2_qualified_required'])
        self.assertEqual(r.design()['model_revision'],'v41_rev18')
        self.assertEqual(r.design()['preceding_series'],'rev12_stopped_on_unknown_current_citation_preserved_not_resumed')

    def test_retirement_is_rechecked_against_live_host(self):
        with patch.object(h,'current_identity_present',return_value=True),self.assertRaisesRegex(ValueError,'still present'):
            h.expected_transition(h.host())

    def test_independent_retirement_cannot_hide_missing_actor_or_failure(self):
        original=h.read
        for field,value in [('owned_count',86),('watcher_retired',False),('all_owned_processes_retired',False)]:
            def changed(path,field=field,value=value):
                row=original(path)
                if Path(path)==h.PREVIOUS/'independent_cancellation_identity_verified_001.json':row[field]=value
                return row
            with self.subTest(field=field),patch.object(h,'read',side_effect=changed),self.assertRaises(ValueError):
                h.expected_transition(h.host())

    def actual_stages(self):
        value=json.loads((p.VALIDATION/'functional_validation_001.json').read_text())
        records=value['stage_bindings'];stages={k:json.loads(Path(v['path']).read_text()) for k,v in records.items()}
        for name,key in (('feedback_receipts','records'),('feedback_assessments','assessments')):
            stages[name]=[json.loads(Path(v['path']).read_text()) for v in stages['feedback'][key]]
        return value,records,stages

    def test_actual_mixed_component_gate_retains_classification_noaction(self):
        value,proofs=p.bounded_evidence();budget=p.expected_machine_budget(h.host())
        self.assertEqual(value['counts']['actual_live_calls'],4)
        self.assertEqual(value['original_fresh_proposal_outcome'],'CONTRACT_PASS_NOT_TRAINABLE')
        self.assertFalse(value['per_task_provenance']['classification']['fresh_current_proposal'])
        self.assertEqual(value['per_task_provenance']['classification']['historical_trial_id'],'t012_dd676002')
        self.assertFalse(value['feedback_scope']['fresh_classification_idea_fit_feedback_chain'])
        self.assertFalse(value['quality_diagnostics']['all_window_nonworse'])
        self.assertEqual(budget['retired_current_boot_count'],value['counts']['retired_registered_identities'])
        self.assertEqual(len(budget['historical_registered_identities']),605)
        self.assertGreater(len(proofs),20)

    def test_noaction_and_recorded_origin_cannot_be_promoted_to_fresh(self):
        _,records,stages=self.actual_stages()
        mutations=[('initial_proposals','status','PASS'),
            ('initial_noaction_review','fresh_classification_proposal_claimed',True),
            ('component_admission','fresh_classification_proposal_claimed',True)]
        for target,key,val in mutations:
            changed=copy.deepcopy(stages);changed[target][key]=val
            with self.subTest(target=target),self.assertRaises(ValueError):p.validate_component_stages(changed,records)
        changed=copy.deepcopy(stages);changed['component_plan']['component_provenance']['classification']['fresh_current_proposal']=True
        with self.assertRaises(ValueError):p.validate_component_stages(changed,records)

    def test_real_refits_reload_and_temporal_quality_cannot_be_faked(self):
        _,records,stages=self.actual_stages()
        for field,val in [('reload_prediction_equal',False),('fit_completed',False),('returncode',1)]:
            changed=copy.deepcopy(stages);changed['training']['cases'][0][field]=val
            with self.subTest(field=field),self.assertRaises(ValueError):p.validate_component_stages(changed,records)
        changed=copy.deepcopy(stages);changed['training']['quality_diagnostics']['all_window_nonworse_predicate']=True
        with self.assertRaisesRegex(ValueError,'temporal window'):p.validate_component_stages(changed,records)
        changed=copy.deepcopy(stages);changed['training_review']['full_run_or_target_quality_established']=True
        with self.assertRaises(ValueError):p.validate_component_stages(changed,records)

    def test_feedback_must_be_delivered_and_pass_strict_contract(self):
        _,records,stages=self.actual_stages()
        self.assertEqual(p.validate_feedback_stages(stages,records)['feedback_calls'],2)
        for target,key,val in [('feedback_assessments','fresh_numeric_feedback_pre_http_gate_passed',False),
                               ('feedback_receipts','raw_rejections',1),('feedback_receipts','terminal_admission_failure',{'reason':'unknown_fact'})]:
            changed=copy.deepcopy(stages);changed[target][0][key]=val
            with self.subTest(key=key),self.assertRaises(ValueError):p.validate_feedback_stages(changed,records)

    def test_actual_validation_record_accepts_nested_exact_qualifier_review(self):
        # Full real bounded gate plus real qualifier review, isolated temporary
        # prelaunch metadata only. No experiment root, auth or actor is created.
        functional,_=p.bounded_evidence();equivalence=p.constructor_equivalence()
        archive={**equivalence['candidate_archive'],'source_files':equivalence['candidate_source_files']}
        with tempfile.TemporaryDirectory() as directory:
            out=Path(directory)
            def save(name,value):
                q=out/name;q.write_text(json.dumps(value));return r.file_record(q)
            constructor=save('constructor_reuse_001.json',equivalence)
            budget=save('machine_readiness_final.json',{'scope':'isolated test fixture; never used by freeze'})
            common={'candidate_sha256':p.CANDIDATE,'fits':0,'api_calls':0,'launches':0,
                'source_sha256':{str(HERE/'run_v41_rev13_comparison.py'):r.sha(HERE/'run_v41_rev13_comparison.py')}}
            contract=save('contract.json',{**common,'status':'PASS','tests_failed':0,'tests_passed':1})
            review=save('review.json',{**common,'status':'PASS_REVIEW','findings':[]})
            validation=save('prelaunch.json',{'schema':'v41_rev13_prelaunch_stage_validation_v1',
                'candidate_sha256':p.CANDIDATE,'source_sha256':archive['source_files'],'quality_claim':False,'full_run_qualified':False,
                'new_fits':0,'new_api_calls':0,'new_constructors':0,
                'bounded_functional_validation':r.file_record(p.VALIDATION/'functional_validation_001.json'),
                'constructor_reuse':constructor,'current_host_readiness':budget,'evidence_files':[contract,review],
                'runner_contract':contract,'independent_review':review})
            with patch.object(p,'OUT',out),patch.object(r,'load_module',return_value=p),patch.object(p,'bounded_evidence',return_value=(functional,{})):
                self.assertEqual(r.validation_record(validation['path'],archive),validation)
                bad=copy.deepcopy(functional);bad['stage_evidence']=[v for v in bad['stage_evidence']
                    if not v['path'].endswith('/independent_qualifier_review_001.json')]
                with patch.object(p,'bounded_evidence',return_value=(bad,{})),self.assertRaisesRegex(ValueError,'qualifier review'):
                    r.validation_record(validation['path'],archive)


if __name__=='__main__':unittest.main(verbosity=2)
