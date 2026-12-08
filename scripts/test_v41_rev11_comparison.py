"""Pure metadata/source checks for the unregistered rev11 draft; no actors."""
import ast
import copy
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
h=load('v41_rev11_host_transition');p=load('v41_rev11_prerequisites');r=load('run_v41_rev11_comparison')

def stage_fixture():
    """Saved actual evidence, mutated in memory only for guard rejection tests."""
    base=p.VALIDATION/'bounded_repair_001'
    paths={'initial_proposals':base/'live_feature_contract_001/summary.json',
        'initial_review':p.VALIDATION/'independent_live_review_001.json',
        'training':base/'actual_feature_contract_001/summary.json',
        'training_plan':base/'actual_feature_contract_001/plan.json',
        'training_review':p.VALIDATION/'independent_training_review_001.json',
        'regression_feedback_raw':base/'live_numeric_feedback_001/summary.json',
        'regression_feedback_review':p.VALIDATION/'independent_feedback_duplicate_review_001.json',
        'classification_feedback':base/'live_classification_feedback_supplement_001/summary.json',
        'classification_review':p.VALIDATION/'independent_first_classification_feedback_review_001.json'}
    records={key:r.file_record(path) for key,path in paths.items()}
    stages={key:r.read(path) for key,path in paths.items()}
    for role,summary in (('regression_receipt','regression_feedback_raw'),('classification_receipt','classification_feedback')):
        stages[role]=r.read(r.check_file(stages[summary]['records'][0]))
    return stages,records

class SourcePreparationTests(unittest.TestCase):
    def setUp(self):
        for guard in (patch.object(socket.socket,'connect',side_effect=AssertionError('No network')),
                      patch.object(subprocess,'Popen',side_effect=AssertionError('No child execution')),
                      patch.object(os,'kill',side_effect=AssertionError('No signals'))):
            guard.start();self.addCleanup(guard.stop)

    def test_exact_second_host_transition_keeps_all_historical_clocks_and_identities(self):
        current=h.host();value=h.expected_transition(current)
        previous,inherited,identities=h.historical_evidence(current)
        self.assertEqual(value['historical_identity_count'],451)
        self.assertEqual(value['original_clock'],{key:inherited[key] for key in h.CLOCK_KEYS})
        self.assertEqual(len({h.identity_key(row) for row in identities}),451)
        self.assertEqual(value['last_used_authorization'],previous['user_extension']['record'])
        self.assertEqual(value['last_used_deadline_utc'],'2026-10-25T22:25:01.380106+00:00')
        self.assertTrue(value['no_new_wave_authorization'])
        self.assertEqual(value['fits'],0);self.assertEqual(value['api_calls'],0)

    def test_additional_reboot_or_namespace_change_fails_closed(self):
        for key in ('boot_id','pid_namespace','pid1_comm'):
            with self.subTest(key=key),self.assertRaisesRegex(ValueError,'Exact current host'):
                h.expected_transition({**h.NEW_HOST,key:'unexpected'})
        with self.assertRaises(ValueError):h.assert_current(h.OLD_HOST)

    def test_identity_checks_never_reinterpret_old_numeric_pids(self):
        current=h.host();stat=Path('/proc/self/stat').read_text().rsplit(')',1)[1].split()
        row={'pid':os.getpid(),'start_ticks':stat[19],'boot_id':current['boot_id'],'namespace':current['pid_namespace']}
        self.assertTrue(h.current_identity_present(row,current))
        self.assertFalse(h.current_identity_present({**row,'start_ticks':str(int(row['start_ticks'])+1)},current))
        for changed in ({**row,'boot_id':h.OLD_HOST['boot_id']},{**row,'namespace':'pid:[bad]'},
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
        for field,call in [('SOURCE_REVIEW_SHA',p.constructor_equivalence),('FUNCTIONAL_SHA',p.bounded_evidence),('RETIREMENT_SHA',p.bounded_evidence)]:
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
        old=(HERE/'run_v41_rev10_comparison.py').read_text().replace('v41_rev10','v41_rev11').replace('audit_v41_rev15_tools.py','audit_v41_rev16_tools.py')
        functions=lambda text:{n.name:ast.dump(n,include_attributes=False) for n in ast.parse(text).body if isinstance(n,ast.FunctionDef)}
        a,b=functions(old),functions((HERE/'run_v41_rev11_comparison.py').read_text())
        self.assertEqual(set(a),set(b))
        changed={name for name in a if a[name]!=b[name]}
        self.assertLessEqual(changed,{'design','dependencies','prepare','validation_record'})
        for name in ('launch','suite','attempt','probe','validate_probe','completed','evaluate','promotion','ready',
                     'require_monitor','dispatch_batches','terminal','wait_batch','abort_pending','validate_user_extension','effective_deadline'):
            self.assertEqual(a[name],b[name],name)

    def test_monitor_source_semantics_and_native_probe_wire_unchanged(self):
        for name in ('watch_v41_rev10_trace.py','v41_rev10_monitor_safety_v2.py','observe_v41_rev10_early_chain.py','export_frankenml_trace_v41_rev10.py'):
            expected=(HERE/name).read_text().replace('v41_rev10','v41_rev11').replace('audit_v41_rev15_tools.py','audit_v41_rev16_tools.py')
            self.assertEqual(expected,(HERE/name.replace('rev10','rev11')).read_text())
        expected=(HERE/'probe_v41_rev10_provider.py').read_text().replace('0a07bf5a677d707b16e3cf3d59fff8dd5c5911d48bc6468cc724c2c33ae3e4da',p.CANDIDATE)
        self.assertEqual(expected,(HERE/'probe_v41_rev11_provider.py').read_text())
        self.assertEqual(r.sha(HERE/'probe_v41_rev11_provider.py'),r.PROBE_SHA)

    def test_exact_candidate_predecessor_qualifier_and_all_19_guards(self):
        self.assertEqual(r.CANDIDATE_SHA256,p.CANDIDATE)
        self.assertEqual(r.INTERRUPTED_PLAN,p.PREVIOUS/'comparison_three_hour/comparison_plan.json')
        self.assertEqual(r.QUALIFIER_PATH,HERE/'audit_v41_rev16_tools.py')
        self.assertEqual(r.sha(r.QUALIFIER_PATH),r.QUALIFIER_SHA256)
        self.assertEqual(len(r.QUALIFIER_CHECKS),19)
        self.assertEqual(r.OUTER_WALL_SECONDS,10800)
        self.assertEqual(r.SETTINGS['seconds'],10620)
        self.assertEqual(r.PROMOTION['target_rmse_raw'],.30)
        self.assertEqual(r.PROMOTION['target_macro_f1'],.68)
        self.assertTrue(r.PROMOTION['all_2_qualified_required'])

    def test_actual_bounded_stages_are_distinct_and_original_fail_is_retained(self):
        stages,records=stage_fixture();before=copy.deepcopy(stages)
        result=p.validate_stage_values(stages,records)
        self.assertEqual(result['live_calls'],4)
        self.assertEqual(result['physical_fits'],6)
        self.assertEqual(result['exact_reloads'],6)
        self.assertEqual(result['regression_raw_feedback_status'],'FAIL')
        self.assertTrue(result['regression_measured_duplicate'])
        self.assertEqual(result['post_feedback_recipes_trained'],0)
        self.assertFalse(result['full_run_qualified'])
        self.assertEqual(stages,before)

    def test_final_bounded_pins_and_current_retirement_are_read_only(self):
        value,proofs=p.bounded_evidence();readiness=p.expected_machine_budget(h.host())
        self.assertEqual(value['counts']['actual_live_calls'],4)
        self.assertGreater(len(proofs),50)
        self.assertEqual(len(readiness['historical_registered_identities']),451)
        self.assertEqual(len(readiness['registered_current_host_identities']),12)
        self.assertEqual(readiness['retired_current_boot_count'],12)
        self.assertFalse(readiness['new_wave_authorized_by_this_readiness'])
        self.assertEqual(readiness['new_fits'],0);self.assertEqual(readiness['new_api_calls'],0)
        self.assertEqual(readiness['new_constructors'],0)
        self.assertFalse(p.OUT.exists())

    def test_live_bounded_identity_still_blocks_despite_stored_retirement(self):
        with patch.object(p,'current_identity_present',return_value=True),self.assertRaisesRegex(ValueError,'remains alive'):
            p.expected_machine_budget(h.host())

    def test_actual_stage_mutations_cannot_relabel_failures_or_invent_calls_fits(self):
        stages,records=stage_fixture()
        changes=[('initial_proposals','actual_live_calls',4),('initial_proposals','both_trainable',False),
            ('initial_review','status','FAIL'),('training_plan','candidate_sha256','0'*64),
            ('training','physical_worker_fits',5),('training','full_refit_workers',1),
            ('training_review','reload_checks',5),('regression_feedback_raw','status','PASS'),
            ('regression_receipt','passed',True),('regression_receipt','no_measured_duplicates',True),
            ('regression_receipt','terminal_admission_failure',{'reason':'fatal'}),
            ('regression_feedback_review','both_temporal_windows_delivered',False),
            ('regression_feedback_review','regression_transport_and_semantic_contract_passed',False),
            ('classification_feedback','actual_live_calls',2),('classification_feedback','original_FAIL_modified',True),
            ('classification_review','first_classification_feedback_call',False),
            ('classification_review','regression_retry_calls',1),('classification_review','followup_trained',True),
            ('classification_review','original_feedback_FAIL_preserved',False)]
        for stage,field,value in changes:
            changed=copy.deepcopy(stages);changed[stage][field]=value
            with self.subTest(stage=stage,field=field),self.assertRaises(ValueError):p.validate_stage_values(changed,records)
        for field in ('fit_completed','reload_prediction_equal'):
            changed=copy.deepcopy(stages);changed['training']['cases'][0][field]=False
            with self.subTest(field=field),self.assertRaises(ValueError):p.validate_stage_values(changed,records)
        changed=copy.deepcopy(stages);changed['training']['quality_diagnostics']['selection_guard_modified']=True
        with self.assertRaises(ValueError):p.validate_stage_values(changed,records)

    def test_measured_duplicate_exception_does_not_accept_citation_or_semantic_failures(self):
        stages,records=stage_fixture()
        for field,value in (('citations_bound',False),('raw_rejections',1),('sdk_retries',1),
                            ('production_request_outcome','error'),('error_type','ValueError'),('fits',1)):
            changed=copy.deepcopy(stages);changed['regression_receipt'][field]=value
            with self.subTest(field=field),self.assertRaises(ValueError):p.validate_stage_values(changed,records)


if __name__=='__main__':unittest.main(verbosity=2)
