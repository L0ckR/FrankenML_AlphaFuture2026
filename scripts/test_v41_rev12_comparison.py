"""Pure metadata/source checks for the unregistered rev12 draft; no actors."""
import ast
import copy
import importlib.util
import json
import os
from pathlib import Path
import socket
import subprocess
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

HERE=Path(__file__).resolve().parent
def load(name):
    spec=importlib.util.spec_from_file_location(name,HERE/(name+'.py'))
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module
h=load('v41_rev12_host_transition');p=load('v41_rev12_prerequisites');r=load('run_v41_rev12_comparison')

def component_fixture():
    b=p.VALIDATION
    paths={'initial_proposals':b/'bounded_repair_001/live_feature_contract_001/summary.json',
        'initial_review':b/'independent_noaction_live_review_001.json','component_plan':b/'component_validation_plan_002.json',
        'component_admission':b/'component_validation_002/offline_admission/summary.json',
        'component_review':b/'independent_root_component_fit_prerequisites_001.json',
        'training':b/'component_validation_002/actual_training/summary.json',
        'training_plan':b/'component_validation_002/actual_training/plan.json',
        'training_review':b/'independent_component_training_review_001.json',
        'feedback':b/'component_validation_002/numeric_feedback/summary.json',
        'feedback_review':b/'independent_component_feedback_review_001.json'}
    stages={key:r.read(path) for key,path in paths.items()}
    for target,key in (('feedback_receipts','records'),('feedback_assessments','assessments')):
        stages[target]=[r.read(r.check_file(row)) for row in stages['feedback'][key]]
    return stages,{key:r.file_record(path) for key,path in paths.items()}


class SourcePreparationTests(unittest.TestCase):
    def setUp(self):
        for guard in (patch.object(socket.socket,'connect',side_effect=AssertionError('No network')),
                      patch.object(subprocess,'Popen',side_effect=AssertionError('No child execution')),
                      patch.object(os,'kill',side_effect=AssertionError('No signals'))):
            guard.start();self.addCleanup(guard.stop)

    def test_exact_same_host_retirement_transition_keeps_all_historical_clocks_and_identities(self):
        current=h.host();value=h.expected_transition(current)
        previous,inherited,identities=h.historical_evidence(current)
        self.assertEqual(value['historical_identity_count'],506)
        self.assertEqual(value['original_clock'],{key:inherited[key] for key in h.CLOCK_KEYS})
        self.assertEqual(len({h.identity_key(row) for row in identities}),506)
        self.assertEqual(value['last_used_authorization'],previous['user_extension']['record'])
        self.assertEqual(value['last_used_deadline_utc'],'2026-10-25T23:53:41.759743+00:00')
        self.assertTrue(value['no_new_wave_authorization'])
        self.assertEqual(value['fits'],0);self.assertEqual(value['api_calls'],0)

    def test_additional_reboot_or_namespace_change_fails_closed(self):
        for key in ('boot_id','pid_namespace','pid1_comm'):
            with self.subTest(key=key),self.assertRaisesRegex(ValueError,'Exact current host'):
                h.expected_transition({**h.NEW_HOST,key:'unexpected'})
        with self.assertRaises(ValueError):h.assert_current(h._prior.OLD_HOST)

    def test_identity_checks_never_reinterpret_old_numeric_pids(self):
        current=h.host();stat=Path('/proc/self/stat').read_text().rsplit(')',1)[1].split()
        row={'pid':os.getpid(),'start_ticks':stat[19],'boot_id':current['boot_id'],'namespace':current['pid_namespace']}
        self.assertTrue(h.current_identity_present(row,current))
        self.assertFalse(h.current_identity_present({**row,'start_ticks':str(int(row['start_ticks'])+1)},current))
        for changed in ({**row,'boot_id':h._prior.OLD_HOST['boot_id']},{**row,'namespace':'pid:[bad]'},
                        {**row,'extra':1},{**row,'pid':True}):
            with self.assertRaises(ValueError):h.current_identity_present(changed,current)

    def test_changed_host_proof_pin_is_rejected(self):
        pins=dict(h.PINS);pins[next(iter(pins))]='0'*64
        with patch.object(h,'PINS',pins),self.assertRaisesRegex(ValueError,'proof changed'):
            h.historical_evidence(h.host())

    def test_constructor_receipts_are_reused_by_exact_source_equivalence(self):
        proof=p.constructor_equivalence();old=p.previous_plan()
        self.assertEqual(proof['changed_modules'],['frankenml_llm.py'])
        self.assertEqual(proof['unchanged_modules'],57)
        self.assertTrue(proof['planner_constructor_ast_identical'])
        self.assertEqual(proof['historical_contracts'],old['contracts_file'])
        self.assertEqual(proof['historical_preparation'],old['preparation'])
        self.assertEqual(proof['new_constructors'],0)

    def test_missing_source_or_bounded_pins_stops_before_using_them(self):
        for field,call in [('SOURCE_REVIEW_SHA',p.constructor_equivalence),('FUNCTIONAL_SHA',p.bounded_evidence),
                           ('RETIREMENT_SHA',p.bounded_evidence),('AGGREGATE_REVIEW_SHA',p.bounded_evidence)]:
            with self.subTest(field=field),patch.object(p,field,None),self.assertRaisesRegex(ValueError,'pending'):
                call()

    def test_draft_does_not_create_constructor_auth_plan_or_registration(self):
        with self.assertRaisesRegex(ValueError,'constructors are forbidden'):r.prepare(None)
        with self.assertRaisesRegex(ValueError,'Pending separate explicit authorization'):
            r.freeze(SimpleNamespace(user_extension=None))
        self.assertFalse(r.USER_EXTENSION_PATH.exists())
        self.assertFalse(r.PROTOCOL_OUTPUT.exists())
        self.assertFalse((p.OUT/'live_tracing').exists())

    def test_critical_runner_functions_remain_ast_identical_after_namespacing(self):
        old=(HERE/'run_v41_rev11_comparison.py').read_text().replace('v41_rev11','v41_rev12').replace('audit_v41_rev16_tools.py','audit_v41_rev17_tools.py')
        functions=lambda text:{n.name:ast.dump(n,include_attributes=False) for n in ast.parse(text).body if isinstance(n,ast.FunctionDef)}
        a,b=functions(old),functions((HERE/'run_v41_rev12_comparison.py').read_text())
        self.assertEqual(set(a),set(b))
        changed={name for name in a if a[name]!=b[name]}
        self.assertLessEqual(changed,{'design','dependencies','prepare','validation_record'})
        for name in ('launch','suite','attempt','probe','validate_probe','completed','evaluate','promotion','ready',
                     'require_monitor','dispatch_batches','terminal','wait_batch','abort_pending','validate_user_extension','effective_deadline'):
            self.assertEqual(a[name],b[name],name)

    def test_monitor_source_semantics_and_native_probe_wire_unchanged(self):
        for name in ('watch_v41_rev11_trace.py','v41_rev11_monitor_safety_v2.py','observe_v41_rev11_early_chain.py','export_frankenml_trace_v41_rev11.py'):
            expected=(HERE/name).read_text().replace('v41_rev11','v41_rev12').replace('audit_v41_rev16_tools.py','audit_v41_rev17_tools.py')
            self.assertEqual(expected,(HERE/name.replace('rev11','rev12')).read_text())
        expected=(HERE/'probe_v41_rev11_provider.py').read_text().replace('ee64e493c9cc00bfccb29ca74badca07e2d0ecbbf604361b796bde42dfab5b0d',p.CANDIDATE)
        self.assertEqual(expected,(HERE/'probe_v41_rev12_provider.py').read_text())
        self.assertEqual(r.sha(HERE/'probe_v41_rev12_provider.py'),r.PROBE_SHA)

    def test_exact_candidate_predecessor_qualifier_and_all_19_guards(self):
        self.assertEqual(r.CANDIDATE_SHA256,p.CANDIDATE)
        self.assertEqual(r.INTERRUPTED_PLAN,p.PREVIOUS/'comparison_three_hour/comparison_plan.json')
        self.assertEqual(r.QUALIFIER_PATH,HERE/'audit_v41_rev17_tools.py')
        self.assertEqual(r.sha(r.QUALIFIER_PATH),r.QUALIFIER_SHA256)
        self.assertEqual(len(r.QUALIFIER_CHECKS),19)
        self.assertEqual(r.OUTER_WALL_SECONDS,10800)
        self.assertEqual(r.SETTINGS['seconds'],10620)
        self.assertEqual(r.PROMOTION['target_rmse_raw'],.30)
        self.assertEqual(r.PROMOTION['target_macro_f1'],.68)
        self.assertTrue(r.PROMOTION['all_2_qualified_required'])

    def test_completed_component_proofs_keep_scope_and_retirements_exact(self):
        output_existed=p.OUT.exists()
        value,proofs=p.bounded_evidence();readiness=p.expected_machine_budget(h.host())
        self.assertEqual(value['counts']['actual_live_calls'],4)
        self.assertEqual(value['counts']['fresh_regression_candidates'],0)
        self.assertFalse(value['fresh_regression_proposal_claimed'])
        self.assertGreater(len(proofs),50)
        self.assertEqual(len(readiness['historical_registered_identities']),506)
        self.assertEqual(len(readiness['registered_current_host_identities']),11)
        self.assertFalse(readiness['new_wave_authorized_by_this_readiness'])
        self.assertEqual(readiness['new_fits'],0)
        self.assertEqual(readiness['new_api_calls'],0)
        self.assertEqual(readiness['new_constructors'],0)
        self.assertEqual(p.OUT.exists(),output_existed)

    def validation_fixture(self, output):
        """Actual immutable bounded proofs plus isolated prelaunch metadata."""
        sources=r.read(p.VALIDATION/'independent_model_helper_source_review_001.json')['source_sha256']
        archive={**r.file_record(p.ARCHIVE),'source_files':sources}
        def save(name,value):
            path=output/name
            with path.open('x') as stream:json.dump(value,stream)
            return r.file_record(path)
        reuse=save('constructor_reuse_001.json',{'fixture':'source-only constructor reuse binding'})
        readiness=save('machine_readiness_final.json',{'fixture':'source-only readiness binding'})
        source_paths=r.read(p.VALIDATION/'orchestration_source_readiness_001.json')['source_sha256']
        stage={'status':'PASS','candidate_sha256':p.CANDIDATE,'fits':0,'api_calls':0,'launches':0,
            'source_sha256':{path:r.sha(path) for path in source_paths},'tests_failed':0,'tests_passed':1,'findings':[]}
        runner=save('runner_fixture.json',stage);review=save('review_fixture.json',{**stage,'status':'PASS_REVIEW'})
        value={'schema':'v41_rev12_prelaunch_stage_validation_v1','candidate_sha256':p.CANDIDATE,
            'source_sha256':sources,'quality_claim':False,'full_run_qualified':False,
            'new_fits':0,'new_api_calls':0,'new_constructors':0,
            'bounded_functional_validation':r.file_record(p.VALIDATION/'functional_validation_001.json'),
            'constructor_reuse':reuse,'current_host_readiness':readiness,
            'runner_contract':runner,'independent_review':review,'evidence_files':[runner,review]}
        return Path(save('prelaunch_fixture.json',value)['path']),archive

    def test_actual_validation_record_accepts_source_bound_nested_qualifier_proof(self):
        functional,_=p.bounded_evidence()
        self.assertNotIn(r.file_record(r.QUALIFIER_PATH),functional['stage_evidence'])
        self.assertIn(r.file_record(p.VALIDATION/'independent_root_qualifier_review_001.json'),functional['stage_evidence'])
        with tempfile.TemporaryDirectory() as directory:
            output=Path(directory);path,archive=self.validation_fixture(output)
            with patch.object(p,'OUT',output),patch.object(r,'load_module',return_value=p):
                self.assertEqual(r.validation_record(path,archive),r.file_record(path))

    def test_validation_record_rejects_unbound_or_changed_qualifier_review(self):
        functional,proofs=p.bounded_evidence();review_path=p.VALIDATION/'independent_root_qualifier_review_001.json'
        original_read=r.read
        with tempfile.TemporaryDirectory() as directory:
            output=Path(directory);path,archive=self.validation_fixture(output)
            with patch.object(p,'OUT',output),patch.object(r,'load_module',return_value=p):
                unbound=copy.deepcopy(functional);unbound['stage_evidence'].remove(r.file_record(review_path))
                with patch.object(p,'bounded_evidence',return_value=(unbound,proofs)),self.assertRaisesRegex(ValueError,'qualifier review required'):
                    r.validation_record(path,archive)
                for key,value in [('status','FAIL'),('candidate',{'path':str(p.ARCHIVE),'sha256':'0'*64}),
                    ('qualifier',{'path':str(r.QUALIFIER_PATH),'sha256':'0'*64}),('findings',['unresolved']),
                    ('fits',1),('api_calls',1),('external_data_read',True),('frozen_historical_files_modified',True)]:
                    def altered(target,key=key,value=value):
                        result=original_read(target)
                        if Path(target)==review_path:result[key]=value
                        return result
                    with self.subTest(key=key),patch.object(r,'read',side_effect=altered),self.assertRaisesRegex(ValueError,'Exact reviewed current qualifier'):
                        r.validation_record(path,archive)

    def test_current_host_retirement_checked_again_not_only_stored(self):
        with patch.object(h, 'current_identity_present', return_value=True), self.assertRaisesRegex(ValueError, 'still present'):
            h.expected_transition(h.host())

    def test_guard_against_changed_retirement_and_clock_metadata(self):
        original = h.read
        for field, value in [('all_owned_processes_retired', False), ('owned_count', 41), ('watcher_retired', False)]:
            def changed(path, field=field, value=value):
                row = original(path)
                if Path(path).name == 'independent_cancellation_identity_verified_001.json':
                    row[field] = value
                return row
            with self.subTest(field=field), patch.object(h, 'read', side_effect=changed), self.assertRaises(ValueError):
                h.expected_transition(h.host())

    def test_actual_component_origin_and_quality_remain_distinct(self):
        stages,records=component_fixture();before=copy.deepcopy(stages)
        value=p.validate_component_stages(stages,records)
        self.assertEqual(value['fresh_trainable_regression_proposals'],0)
        self.assertEqual(value['fresh_trainable_classification_proposals'],1)
        self.assertEqual(value['physical_training_operations'],6)
        self.assertEqual(value['exact_reloads'],6)
        self.assertFalse(value['fresh_regression_llm_training_feedback_chain'])
        self.assertFalse(value['full_three_hour_quality_validated'])
        self.assertEqual(stages,before)

    def test_component_gate_rejects_relabeling_missing_refit_or_quality_guard_change(self):
        stages,records=component_fixture()
        mutations=[('initial_proposals','status','PASS'),('initial_proposals','both_trainable',True),
            ('initial_proposals','actual_live_calls',3),('initial_proposals','raw_rejections',1),
            ('initial_review','training_gate_satisfied',True),('component_admission','fresh_regression_proposal_claimed',True),
            ('component_admission','fits',1),('component_review','status','FAIL'),
            ('training','physical_worker_fits',5),('training','full_refit_workers',1),
            ('training','new_model_selection_performed',True),('training_review','reload_checks',5),
            ('training_review','quality_or_full_agent_pass_claimed',True),('training_review','all_7_training_actors_retired',False)]
        for stage,key,value in mutations:
            changed=copy.deepcopy(stages);changed[stage][key]=value
            with self.subTest(stage=stage,key=key),self.assertRaises(ValueError):p.validate_component_stages(changed,records)
        for task in ('regression','classification'):
            changed=copy.deepcopy(stages);changed['component_plan']['component_provenance'][task]['fresh_current_proposal']=task=='regression'
            with self.subTest(task=task),self.assertRaises(ValueError):p.validate_component_stages(changed,records)
        for key in ('fit_completed','reload_prediction_equal','finite_predictions'):
            changed=copy.deepcopy(stages);changed['training']['cases'][0][key]=False
            with self.subTest(key=key),self.assertRaises(ValueError):p.validate_component_stages(changed,records)
        for key in ('selection_guard_modified','all_window_nonworse_predicate'):
            changed=copy.deepcopy(stages);changed['training']['quality_diagnostics'][key]=True
            with self.subTest(key=key),self.assertRaises(ValueError):p.validate_component_stages(changed,records)

    def test_actual_numeric_replies_keep_mixed_origin_and_no_followup_training(self):
        stages,records=component_fixture();before=copy.deepcopy(stages)
        value=p.validate_feedback_stages(stages,records)
        self.assertEqual(value['actual_live_calls'],4)
        self.assertEqual(value['feedback_calls'],2)
        self.assertFalse(value['fresh_regression_proposal_claimed'])
        self.assertFalse(value['two_fresh_current_proposal_chains_confirmed'])
        self.assertTrue(value['recorded_regression_component_fit_feedback_confirmed'])
        self.assertTrue(value['fresh_classification_proposal_fit_feedback_confirmed'])
        self.assertEqual(stages,before)

    def test_feedback_contract_cannot_hide_failure_or_invent_causal_use(self):
        stages,records=component_fixture()
        mutations=[('feedback','actual_live_calls',3),('feedback','new_proposal_calls',1),
            ('feedback','fresh_regression_proposal_claimed',True),('feedback','causal_feedback_use_claimed',True),
            ('feedback_review','exact_fresh_score_utility_delivered',False),
            ('feedback_review','both_regression_window_comparisons_delivered',False),
            ('feedback_review','two_fresh_current_proposal_chains_confirmed',True),
            ('feedback_review','original_noaction_preserved',False),('feedback_review','new_followup_recipes_trained',1)]
        for stage,key,value in mutations:
            changed=copy.deepcopy(stages);changed[stage][key]=value
            with self.subTest(stage=stage,key=key),self.assertRaises(ValueError):p.validate_feedback_stages(changed,records)
        for key,value in [('sdk_retries',1),('production_request_outcome','error'),('citations_bound',False),
                          ('terminal_admission_failure',{'reason':'fatal'}),('actual_live_calls',2)]:
            changed=copy.deepcopy(stages);changed['feedback_receipts'][0][key]=value
            with self.subTest(key=key),self.assertRaises(ValueError):p.validate_feedback_stages(changed,records)
        for key,value in [('fresh_numeric_feedback_pre_http_gate_passed',False),('followup_recipe_trained',True),
                          ('causal_use_of_feedback_established',True),('raw_receipt_modified',True)]:
            changed=copy.deepcopy(stages);changed['feedback_assessments'][0][key]=value
            with self.subTest(key=key),self.assertRaises(ValueError):p.validate_feedback_stages(changed,records)


if __name__=='__main__':unittest.main(verbosity=2)
