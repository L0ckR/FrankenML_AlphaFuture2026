"""Source/metadata-only rev15 draft checks; no incomplete proof is accepted."""
import ast
import copy
import importlib.util
import os
from pathlib import Path
import socket
import subprocess
import unittest
from unittest.mock import patch

HERE=Path(__file__).resolve().parent
def load(name):
    spec=importlib.util.spec_from_file_location(name,HERE/(name+'.py'))
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module
h=load('v41_rev10_prerequisites');r=load('run_v41_rev10_comparison')

def stage_fixture():
    """Completed real metadata only; mutations remain in-memory test fixtures."""
    base=h.VALIDATION/'bounded_restart_001'
    paths={
        'initial_proposals':base/'live_feature_contract_001/summary.json',
        'initial_review':h.VALIDATION/'independent_live_review_001.json',
        'training':base/'actual_feature_contract_001/summary.json',
        'training_plan':base/'actual_feature_contract_001/plan.json',
        'regression_feedback_raw':base/'live_numeric_feedback_001/summary.json',
        'regression_feedback_receipt':base/'live_numeric_feedback_001/decision_01/regression_measured_feedback/receipt.json',
        'regression_feedback_review':h.VALIDATION/'independent_feedback_duplicate_review_001.json',
        'classification_feedback':base/'live_classification_feedback_supplement_001/summary.json',
        'classification_review':h.VALIDATION/'independent_classification_feedback_review_001.json'}
    records={key:r.file_record(path) for key,path in paths.items()}
    stages={key:r.read(path) for key,path in paths.items()}
    stages['classification_receipt']=r.read(r.check_file(stages['classification_feedback']['records'][0]))
    return stages,records

class MetadataPreparationTests(unittest.TestCase):
    def setUp(self):
        for blocker in (patch.object(socket.socket,'connect',side_effect=AssertionError('No network')),
            patch.object(subprocess,'Popen',side_effect=AssertionError('No child execution')),
            patch.object(os,'kill',side_effect=AssertionError('No signals'))):
            blocker.start();self.addCleanup(blocker.stop)
    def test_constructor_source_equivalence_preserves_raw_historical_receipts(self):
        value=h.constructor_equivalence();previous=h.previous_plan()
        self.assertEqual(value['unchanged_modules'],57)
        self.assertEqual(value['new_constructors'],0)
        self.assertTrue(value['planner_constructor_ast_identical'])
        self.assertEqual(value['historical_contracts'],previous['contracts_file'])
        self.assertEqual(value['historical_preparation'],previous['preparation'])
        self.assertEqual(value['previous_constructor_reuse'],previous['constructor_reuse'])
        self.assertEqual(value['candidate_archive']['sha256'],h.CANDIDATE)
    def test_changed_candidate_or_review_pin_rejected(self):
        with patch.object(h,'CANDIDATE','0'*64),self.assertRaises(ValueError):h.constructor_equivalence()
        with patch.object(h,'SOURCE_REVIEW_SHA','0'*64),self.assertRaises(ValueError):h.constructor_equivalence()
    def test_cumulative_56_current_and_360_retired_kernel_are_distinct(self):
        previous,inherited,current,evidence=h.retired_predecessor_evidence(h.host_helper().host())
        self.assertEqual(len(current),56);self.assertEqual(len(inherited['historical_registered_identities']),360)
        self.assertEqual(len(inherited['registered_current_host_identities']),24)
        self.assertEqual(inherited['host_namespace'],h.host_helper().NEW_HOST)
        self.assertNotEqual(inherited['host_namespace'],h.host_helper().OLD_HOST)
        self.assertIn('historical_host_transition',inherited)
        self.assertNotIn('host_transition',inherited)
    def test_present_current_identity_blocks_even_with_old_retirement_receipt(self):
        with patch.object(h,'current_identity_present',return_value=True),self.assertRaisesRegex(ValueError,'remains alive'):
            h.retired_predecessor_evidence(h.host_helper().host())
    def test_unexpected_host_or_changed_cancellation_proof_rejected(self):
        current=h.host_helper().host()
        for key in ('boot_id','pid_namespace'):
            with self.assertRaises(ValueError):h.retired_predecessor_evidence({**current,key:'unexpected'})
        with patch.object(h,'CANCEL_SHA','0'*64),self.assertRaises(ValueError):h.retired_predecessor_evidence(current)
    def test_missing_or_malformed_completed_pins_fail_before_loading_proof(self):
        for value in (None,'','pending','0'*63,0):
            with patch.object(h,'FUNCTIONAL_SHA',value),self.assertRaisesRegex(ValueError,'pending'):
                h.bounded_evidence()
        with patch.object(h,'FUNCTIONAL_SHA','0'*64),patch.object(h,'RETIREMENT_SHA',None),self.assertRaisesRegex(ValueError,'pending'):
            h.bounded_evidence()
    def test_no_implicit_constructor_or_authorization(self):
        with self.assertRaisesRegex(ValueError,'constructors are forbidden'):r.prepare(None)
        self.assertFalse(r.USER_EXTENSION_PATH.exists());self.assertFalse(r.PROTOCOL_OUTPUT.exists())
        self.assertFalse((h.OUT/'live_tracing').exists())
    def test_critical_execution_deadline_barrier_and_promotion_unchanged(self):
        old=(HERE/'run_v41_rev9_comparison.py').read_text().replace('v41_rev9','v41_rev10').replace('audit_v41_rev14_tools.py','audit_v41_rev15_tools.py')
        functions=lambda source:{n.name:ast.dump(n,include_attributes=False) for n in ast.parse(source).body if isinstance(n,ast.FunctionDef)}
        a,b=functions(old),functions((HERE/'run_v41_rev10_comparison.py').read_text())
        self.assertEqual(set(a),set(b))
        changes=[name for name in a if a[name]!=b[name]]
        self.assertEqual(changes,['design','dependencies','validation_record'])
        for name in ('launch','suite','attempt','probe','validate_probe','completed','evaluate','promotion','ready',
            'require_monitor','dispatch_batches','terminal','wait_batch','abort_pending','validate_user_extension','effective_deadline'):
            self.assertEqual(a[name],b[name],name)
    def test_monitor_guards_and_native_provider_wire_unchanged(self):
        for name in ('watch_v41_rev9_trace.py','v41_rev9_monitor_safety_v2.py','observe_v41_rev9_early_chain.py','export_frankenml_trace_v41_rev9.py'):
            expected=(HERE/name).read_text().replace('v41_rev9','v41_rev10').replace('audit_v41_rev14_tools.py','audit_v41_rev15_tools.py')
            self.assertEqual(expected,(HERE/name.replace('rev9','rev10')).read_text())
        expected=(HERE/'probe_v41_rev9_provider.py').read_text().replace('366cd06d1e763c619bafedd35104608f8a9a9237a620aaf760e218bfd935e150',h.CANDIDATE)
        self.assertEqual(expected,(HERE/'probe_v41_rev10_provider.py').read_text())
    def test_exact_qualifier_19_guards_and_probe_source_bindings(self):
        reuse=h.constructor_equivalence();archive={**reuse['candidate_archive'],'source_files':reuse['candidate_source_files']}
        qualifier=r.qualifier_record(r.QUALIFIER_PATH,r.QUALIFIER_SHA256,{'v41':archive})
        self.assertEqual(qualifier['sha256'],'2d5ba24709835b7ed2d4a50558f643f9630afe190c5a4b2b6064ed3399dffb05')
        self.assertEqual(len(r.QUALIFIER_CHECKS),19);self.assertEqual(r.sha(HERE/'probe_v41_rev10_provider.py'),r.PROBE_SHA)

    def test_stage_specific_actual_evidence_preserves_novelty_fail(self):
        stages,records=stage_fixture();before=copy.deepcopy(stages)
        outcome=h.validate_stage_values(stages,records)
        self.assertEqual(stages,before)
        self.assertEqual(outcome['initial_novel_recipes'],2)
        self.assertEqual(outcome['live_calls'],4)
        self.assertEqual(outcome['successful_numeric_feedback_responses'],2)
        self.assertEqual(outcome['regression_raw_feedback_status'],'FAIL')
        self.assertFalse(outcome['regression_feedback_novelty'])
        self.assertFalse(outcome['full_run_qualified'])
        self.assertEqual(outcome['post_feedback_recipes_trained'],0)
        self.assertEqual(h.stage_evidence({'stage_evidence':records,'evidence_files':list(records.values())}),outcome)

    def test_initial_novelty_and_before_fit_evidence_cannot_use_feedback_exception(self):
        original,records=stage_fixture()
        mutations=[('initial_proposals','status','FAIL'),('initial_proposals','no_pending_duplicates',False),
            ('training','physical_worker_fits',5),('training','full_refit_workers',1),
            ('training_plan','live_contract',{'path':'wrong','sha256':'0'*64})]
        for stage,key,value in mutations:
            with self.subTest(stage=stage,key=key):
                changed=copy.deepcopy(original);changed[stage][key]=value
                with self.assertRaises(ValueError):h.validate_stage_values(changed,records)
        changed=copy.deepcopy(original);changed['initial_review']['cases'][0]['no_measured_duplicates']=False
        with self.assertRaises(ValueError):h.validate_stage_values(changed,records)

    def test_feedback_failure_exception_requires_exact_independent_diagnosis(self):
        original,records=stage_fixture()
        mutations=[('regression_feedback_raw','status','PASS'),('regression_feedback_receipt','passed',True),
            ('regression_feedback_receipt','terminal_admission_failure',{'reason':'semantic_error'}),
            ('regression_feedback_receipt','fits',1),('regression_feedback_receipt','sdk_retries',1),
            ('regression_feedback_receipt','raw_rejections',1),
            ('regression_feedback_review','ordinary_pending_duplicate',False),
            ('regression_feedback_review','exact_numeric_and_both_windows_delivered',False),
            ('regression_feedback_review','transport_parser_citations_and_production_admission_passed',False),
            ('regression_feedback_review','new_API_calls',1),('regression_feedback_review','raw_receipts_modified',True)]
        for stage,key,value in mutations:
            with self.subTest(stage=stage,key=key):
                changed=copy.deepcopy(original);changed[stage][key]=value
                with self.assertRaises(ValueError):h.validate_stage_values(changed,records)

    def test_class_reply_is_first_separate_response_and_training_is_verified(self):
        original,records=stage_fixture()
        mutations=[('classification_feedback','regression_calls',1),('classification_feedback','actual_live_calls',2),
            ('classification_review','first_classification_feedback_call',False),
            ('classification_review','exact_fresh_score_utility_delivered',False),
            ('classification_review','training_summary',{'path':'wrong','sha256':'0'*64})]
        for stage,key,value in mutations:
            with self.subTest(stage=stage,key=key):
                changed=copy.deepcopy(original);changed[stage][key]=value
                with self.assertRaises(ValueError):h.validate_stage_values(changed,records)
        for stage,key in [('classification_review','evidence_files'),('regression_feedback_review','evidence_files')]:
            changed=copy.deepcopy(original);changed[stage][key]=[]
            with self.assertRaises(ValueError):h.validate_stage_values(changed,records)

    def test_stage_hash_manifest_is_mandatory(self):
        stages,records=stage_fixture()
        value={'stage_evidence':records,'evidence_files':list(records.values())}
        for mutate in ('missing_stage','missing_manifest_pin','changed_hash'):
            changed=copy.deepcopy(value)
            if mutate=='missing_stage':del changed['stage_evidence']['regression_feedback_review']
            elif mutate=='missing_manifest_pin':changed['evidence_files']=[]
            else:
                changed['stage_evidence']['initial_proposals']['sha256']='0'*64
                changed['evidence_files']=list(changed['stage_evidence'].values())
            with self.subTest(mutate=mutate),self.assertRaises(ValueError):h.stage_evidence(changed)

if __name__=='__main__':unittest.main(verbosity=2)
