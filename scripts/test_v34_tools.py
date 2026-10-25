"""Full qualifier unit/replay coverage: no task fits/API/prediction values."""
import copy
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
import zipfile
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
import audit_v34_tools as a

ARCHIVE = ROOT / 'submissions/frankenml_solution_v33_adaptive_evidence_candidate_flat.zip'

def archive_record():
    with zipfile.ZipFile(ARCHIVE) as zipped:
        files={name:a.hashlib.sha256(zipped.read(name)).hexdigest() for name in zipped.namelist()}
    return {'path':str(ARCHIVE),'sha256':a.ARCHIVE_SHA256['v33'],'source_files':files}


class FullQualifierTests(unittest.TestCase):
    def test_exact_root_module_inventory_rejects_extras_missing_or_changed_plan(self):
        record=archive_record()
        with tempfile.TemporaryDirectory() as temporary:
            task=Path(temporary)
            with zipfile.ZipFile(ARCHIVE) as zipped:zipped.extractall(task)
            self.assertTrue(a.source_inventory_audit(task,record)['passed'])
            (task/'hidden_override.py').write_text('')
            self.assertFalse(a.source_inventory_audit(task,record)['passed'])
            (task/'hidden_override.py').unlink()
            (task/'frankenml_llm.py').unlink()
            self.assertFalse(a.source_inventory_audit(task,record)['passed'])
            changed=copy.deepcopy(record);changed['source_files'].pop('frankenml_llm.py')
            with self.assertRaises(ValueError):a.source_inventory_audit(task,changed)
    def test_final_zip_binding_and_unknown_future_release_fail_closed(self):
        self.assertTrue(a.FULL_RUN_QUALIFIER)
        self.assertEqual(a.QUALIFIER_API_VERSION, 1)
        self.assertEqual(a.file_sha(ARCHIVE), a.ARCHIVE_SHA256['v33'])
        for bad in ('0' * 64, 'PENDING_FINAL_V34_ARCHIVE_SHA256', None):
            with self.assertRaises(ValueError): a.private_tools(bad)
        with tempfile.TemporaryDirectory() as temp:
            p = Path(temp) / 'reader.py'; p.write_text('')
            with self.assertRaises(ValueError): a.load_pinned(p, 'unbound')

    def test_exact_error_projection_never_replaces_whole_failed_gate(self):
        expected = {'reason': 'atomic_recipe_integrity', 'trial_id': 't1',
                    'detail': 'atomic recipe lacks exact compiled LLM action'}
        unrelated = {'reason': 'missing_repair_provenance', 'trial_id': 't1'}
        raw = {'integrity': {'passed': False, 'errors': [expected, unrelated]}}
        result = a.remove_exact_errors(raw, [expected], proof_passed=True, scope='test')
        self.assertFalse(result['integrity']['passed'])
        self.assertEqual(result['integrity']['errors'], [unrelated])
        self.assertEqual(result['raw_before_v34_exact_schema_supplement'], raw)
        self.assertEqual(raw['integrity']['errors'], [expected, unrelated])
        for proof in (False, None, 1):
            self.assertEqual(a.remove_exact_errors(raw,[expected],proof_passed=proof,scope='test')['integrity'], raw['integrity'])
        self.assertFalse(a.remove_exact_errors({'integrity':{'passed':False,'errors':[]}}, [],
            proof_passed=True, scope='test')['integrity']['passed'])
        changed = {**expected, 'detail':'some other failed provenance'}
        self.assertFalse(a.remove_exact_errors(raw,[changed],proof_passed=True,scope='test')['integrity']['passed'])

    def test_secondary_extension_requires_exact_new_namespace_and_proof(self):
        fact = 'research_000:secondary.candidate.secondary_01.temporal_history.key.0.cold.rmse'
        expected = {'reason':'research_fact_source_mismatch','call':2,'fact_id':fact}
        absent = {'reason':'research_fact_missing_provenance','call':2,'fact_id':fact}
        unrelated = {'reason':'secondary_fit_provenance_mismatch','trial_id':'research_000','fit_trial_id':'p'}
        raw = {'research_audit':{'passed':False,'errors':[expected,absent,unrelated]},'checks':{}}
        proof = {'secondary_fact_integrity':{'passed':True,'proofs':[{'call':2,'fact_id':fact}]}}
        result = a.secondary_fact_supplement(raw,proof)
        self.assertEqual(result['research_audit']['errors'],[absent,unrelated])
        self.assertFalse(result['checks']['research_evidence_integrity'])
        self.assertEqual(result['v34_secondary_fact_audit']['raw_research_audit'], raw['research_audit'])
        for attack in ('call','namespace','proof_fail'):
            bad = copy.deepcopy(proof)
            if attack == 'call': bad['secondary_fact_integrity']['proofs'][0]['call'] = 3
            elif attack == 'namespace': bad['secondary_fact_integrity']['proofs'][0]['fact_id'] = 'research_000:status'
            else: bad['secondary_fact_integrity']['passed'] = False
            self.assertEqual(a.secondary_fact_supplement(raw,bad)['research_audit'], raw['research_audit'])

    def test_source_bound_production_decoder_rejects_rescue_and_wrong_envelope(self):
        consumer = a.consumer_module()
        with consumer.archive_modules(ARCHIVE,a.ARCHIVE_SHA256['v33']) as (_, planner):
            good = {'event':'response','status':'ok','purpose':'planner','call':1,'request_sha256':'a'*64,
                    'response':'```json\n{"candidates": []}\n```'}
            self.assertTrue(a.response_contract_audit([good],planner)['passed'])
            for bad in ('prefix {"candidates":[]}', '{"child":{"candidates":[]}}',
                        '{"candidates":[],"candidates":[]}', '{"candidates":[]} tail',
                        '{"candidates":[],"unknown":1}', '{"candidates": [NaN]}'):
                self.assertFalse(a.response_contract_audit([{**good,'response':bad}],planner)['passed'])
            self.assertTrue(a.response_contract_audit([{**good,'status':'error','response':'invalid'}],planner)['passed'])

    def test_atomic_selection_missing_cycles_and_new_top_level_weights_fail(self):
        rows = [{'trial_id':'a','purpose':'primary_search','status':'ok','worker_started':True,
            'training_completed':True,'candidate':{'family':'lightgbm'}},
            {'trial_id':'b','purpose':'primary_search','status':'ok','worker_started':True,
            'training_completed':True,'candidate':{'family':'xgboost','parent_id':'a'}}]
        publication = {'members':[{'trial_id':'b','weight':1.}]}
        self.assertTrue(a.selected_ancestry_audit(rows,publication)['passed'])
        for parent in ('missing','b'):
            changed = copy.deepcopy(rows);changed[1]['candidate']['parent_id'] = parent
            self.assertFalse(a.selected_ancestry_audit(changed,publication)['passed'])
        changed=copy.deepcopy(rows);changed[0]['candidate']['parent_id']='b'
        self.assertFalse(a.selected_ancestry_audit(changed,publication)['passed'])
        self.assertFalse(a.selected_ancestry_audit(rows,{'members':[{'trial_id':'a','weight':.5},{'trial_id':'b','weight':.5}]})['passed'])
        self.assertFalse(a.selected_ancestry_audit(rows,{'members':[{'trial_id':'b','weight':True}]})['passed'])

    def test_per_seed_plan_projection_is_pure_and_constructor_specific(self):
        job={'arm':'v33','seed':20261030,'case':'original_classification_shift'}
        key='s20261030/v33/original_classification_shift'
        plan={'archives':{'v33':{'sha256':'bound'}},'contracts':{key:{'path':'contract','sha256':'c'}},'settings':{'seconds':3600}}
        before=copy.deepcopy(plan);projected=a.project_plan(plan,job)
        self.assertEqual(plan,before)
        self.assertEqual(projected['settings']['seed'],20261030)
        self.assertEqual(projected['contracts']['v26'][job['case']],plan['contracts'][key])
        self.assertEqual(projected['archives'],{'v26':plan['archives']['v33']})
        self.assertNotIn('seed',plan['settings'])

    def test_private_full_base_preserves_raw_fail_and_restores_reader_on_error(self):
        raw_reader,compact_reader=object(),object()
        base=SimpleNamespace(evidence=raw_reader)
        plan={'archives':{'v33':{'sha256':a.ARCHIVE_SHA256['v33']}},'contracts':{'s1/v33/c':{}},'settings':{}}
        def run(directory,job,projected,current):
            self.assertEqual(job['arm'],'v26')
            return {'checks':{'repair_provenance':False},'reader':'compact' if current.evidence is compact_reader else 'raw'}
        tools=SimpleNamespace(compact_payload_module=lambda *x,**k:compact_reader)
        out=a.compact_base_evidence(Path('/x'),{'arm':'v33','seed':1,'case':'c'},plan,SimpleNamespace(agent_evidence=run),base,tools)
        self.assertEqual(out['raw_before_v34_compact_wire_replay']['reader'],'raw')
        self.assertFalse(out['checks']['repair_provenance'])
        self.assertIs(base.evidence,raw_reader)
        def broken(*x):
            if base.evidence is compact_reader: raise ValueError('missing repair proof')
            return {}
        with self.assertRaisesRegex(ValueError,'repair'):
            a.compact_base_evidence(Path('/x'),{'arm':'v33','seed':1,'case':'c'},plan,SimpleNamespace(agent_evidence=broken),base,tools)
        self.assertIs(base.evidence,raw_reader)

    def test_finalize_cannot_turn_offline_or_unknown_legacy_failure_into_qualified(self):
        audit={'checks':{'report_exists':True,'source_exact_archive':True,'input_exact_manifest':True,
            'submission_verified':True,'runtime_prediction_hash':True,'research_evidence_integrity':True,
            'ensemble_evidence_integrity':True,'unknown_strict_old_check':False,'asynchronous_execution':False},
            'v34_tools_audit':{'whole_recipe_admission':{'integrity':{'passed':True}}}}
        passed={'passed':True}
        checks=a.finalize_checks(audit,publication=passed,wire={'passed':False},treatment={'passed':False},
            ancestry=passed,repair=passed,sequential=passed,response_contract=passed,
            config_match=True,split_match=True,secondary_budget=passed)
        self.assertFalse(checks['unknown_strict_old_check'])
        self.assertFalse(checks['exact_live_provider_wire'])
        self.assertFalse(checks['llm_proposal_training_feedback'])
        self.assertNotIn('asynchronous_execution',checks)
        self.assertTrue(checks['synchronous_sequential_execution'])
        self.assertTrue(set(a.REQUIRED_CHECKS)<=checks.keys())
        self.assertTrue(all(type(v) is bool for v in checks.values()))

    def test_no_repair_is_not_a_requirement_but_missing_accepted_repair_is_failure(self):
        tools=a.private_tools(a.ARCHIVE_SHA256['v33'])
        self.assertTrue(a.repair_provenance_audit([],[],tools,a.ARCHIVE_SHA256['v33'],{'trained_claim_replay':[]})['passed'])
        forged=[{'event':'repair_proposal','failed_trial_id':'lost','candidate':{'family':'lightgbm'}}]
        self.assertFalse(a.repair_provenance_audit([],forged,tools,a.ARCHIVE_SHA256['v33'],{'trained_claim_replay':[]})['passed'])
        self.assertFalse(a.repair_provenance_audit([],[],tools,a.ARCHIVE_SHA256['v33'],{'trained_claim_replay':[{'passed':False}]})['passed'])

    def test_repair_requires_exact_delivered_failure_and_fresh_response_intent(self):
        tools=a.private_tools(a.ARCHIVE_SHA256['v33'])
        legacy=tools.compact_payload_module(ROOT/'.local_setup/v21_audit_compat/legacy_adapter.py',
            archive_sha256=a.ARCHIVE_SHA256['v33'])
        recipe={'family':'linear','params':{'alpha':1.},'features':{},'target_transform':'none','class_weight_power':0.}
        record={'trial_id':'failed','status':'error','candidate':recipe,'effective_config':recipe,
            'error':'previous stack\n'+'frame\n'*100+'ValueError: synthetic error\n',
            'failure':{'category':'worker_execution','quality_measured':False}}
        requested,effective=legacy._recipe(record),legacy._recipe(record,True)
        latest={'trial_id':'failed','status':'error','family':'linear','quality_measured':False,
            'failure':record['failure'],'exception_type':'ValueError','error':record['error'][-240:],
            'error_sha256':legacy.sha_text(record['error']), 'requested_recipe_sha256':legacy._recipe_sha(requested),
            'effective_recipe_sha256':legacy._recipe_sha(effective),'candidate':requested,'recipe_complete':True}
        facts=[]
        payload={'latest_execution_failure':latest,'observed_facts':facts}
        digest=legacy.sha_text(json.dumps(payload,ensure_ascii=False,separators=(',',':')))
        request={'event':'request','call':1,'purpose':'repair','request_sha256':'a'*64,'payload_sha256':digest,
            'evidence_summary':{'observed_facts':facts,'trial_evidence':[{'trial_id':'failed','status':'error',
                'error_sha256':legacy.sha_text(latest['error'])}]}}
        raw={**copy.deepcopy(recipe),'params':{'alpha':2.},'evidence_claims':[]}
        receipt={'passed':True,'call':1,'request_sha256':'a'*64,
            'observed_facts_sha256':a.hashlib.sha256(a.canonical(facts).encode()).hexdigest()}
        accepted={**copy.deepcopy(raw),'evidence_audit':receipt}
        events=[request,{'event':'request_context','call':1,'purpose':'repair','payload_sha256':digest,'payload':payload},
            {'event':'response','call':1,'purpose':'repair','status':'ok','request_sha256':'a'*64,'response':json.dumps(raw)},
            {'event':'repair_proposal','failed_trial_id':'failed','candidate':accepted}]
        run=lambda rows,ev:a.repair_provenance_audit(rows,ev,tools,a.ARCHIVE_SHA256['v33'],{'trained_claim_replay':[]})
        self.assertTrue(run([record],events)['passed'],run([record],events))
        trained={'trial_id':'repaired','status':'ok','training_completed':True,'origin':'llm','candidate':accepted}
        self.assertTrue(run([record,trained],events)['passed'])
        self.assertFalse(run([record,trained],events[:-1])['passed'])
        self.assertFalse(run([record,trained],events+[copy.deepcopy(events[-1])])['passed'])
        for attack in ('old_failure','wrong_role','changed_intent','lost_receipt'):
            changed=copy.deepcopy(events);row=copy.deepcopy(record)
            if attack=='old_failure':row['error']='different prefix'+row['error']
            elif attack=='wrong_role':changed[0]['purpose']='planner'
            elif attack=='changed_intent':changed[-1]['candidate']['params']['alpha']=9.
            else:changed[-1]['candidate'].pop('evidence_audit')
            self.assertFalse(run([row],changed)['passed'],attack)

    def test_saved_exact_archive_functional_metadata_passes_tools_but_never_live(self):
        # Actual saved Engine runs, no fits and no altered old evidence files.
        atomic_path=HERE/'audit_v34_atomic_ensemble.py'
        self.assertEqual(a.DEPENDENCY_SHA256[str(atomic_path)],a.file_sha(atomic_path))
        runner=a.load_pinned(HERE/'run_v32_comparison.py','_v34_test_wire')
        for case in ('family_transfer_regression_final','family_transfer_classification_final','tabm_engine_final'):
            with self.subTest(case=case):
                report_path=next((ROOT/'versions/v33_adaptive_evidence/validation'/case).glob('**/frankenml_runs/*/report.json'))
                work=report_path.parent
                ensemble,tools,atomic=a.audit_tool_metadata(work,ARCHIVE,a.ARCHIVE_SHA256['v33'])
                self.assertTrue(ensemble['integrity']['passed'],ensemble['integrity'])
                self.assertTrue(tools['integrity']['passed'],tools['integrity'])
                self.assertTrue(atomic['integrity']['passed'],atomic)
                report=json.loads(report_path.read_text())
                events=[json.loads(line) for line in (work/'llm_events.jsonl').read_text().splitlines()]
                self.assertFalse(runner.live_wire_audit(events,report['llm_usage'],'mimo-v2.6-flash')['passed'])
    def test_full_callback_replays_saved_entrypoint_without_claiming_live_quality(self):
        self._full_entrypoint_replay('classification')

    def test_full_callback_replays_real_secondary_budget_and_research_metadata(self):
        self._full_entrypoint_replay('regression')

    def _full_entrypoint_replay(self,kind):
        import numpy as np
        # This is a new read-only harness fixture around unchanged actual
        # synthetic artifacts. It reconstructs a constructor only for replay;
        # it is not a prospective benchmark constructor or a new model fit.
        task=ROOT/'versions/v33_adaptive_evidence/validation/entrypoint_final'/('entrypoint_'+kind)
        report=json.loads((task/'frankenml_report.json').read_text())
        work=Path(report['run_directory']); config=json.loads((work/'config.json').read_text())
        publication=json.loads((work/'submission_state.json').read_text())
        seed=config['seed']; job={'arm':'v33','case':'synthetic_'+kind,'seed':seed,'cpus':[15]}
        key=f's{seed}/v33/synthetic_{kind}'
        old=a.load_pinned(HERE/'run_v26_comparison.py','_v34_readonly_fixture_base')
        _,base=old.helpers()
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary); (root/'task').symlink_to(task,target_is_directory=True)
            env={'FRANKEN_LLM_CONTEXT_TOKENS':'65536','FRANKEN_LLM_REPLY_RESERVE_TOKENS':'8192'}
            (root/'environment.json').write_text(json.dumps(env))
            with np.load(work/'split.npz',allow_pickle=False) as saved:
                arrays={dst:saved[src].tolist() if src in saved.files else [] for src,dst in
                    (('train_idx','train_indices'),('valid_idx','valid_indices'),('confirmation_idx','confirmation_indices'))}
            arrays.update(seed=seed,excluded_indices=[])
            split=root/'split.json';split.write_text(json.dumps(arrays))
            common={'path':str(split),'sha256':a.file_sha(split),'engine_split_hash':report['split_hash']}
            contract={'common_split':common,'effective_config':config,
                'planner_limits':{'max_calls':report['llm_usage']['max_calls'],
                    'max_output_tokens':report['llm_usage']['max_output_tokens']}}
            contract_path=root/'constructor.json';contract_path.write_text(json.dumps(contract))
            settings={'seconds':config['seconds'],'threads':config['threads'],'memory_mb':config['memory_mb'],
                'trials':config['max_trials'],'llm_max_calls':report['llm_usage']['max_calls'],
                'llm_max_tokens':report['llm_usage']['max_output_tokens'],'secondary_fits':config['max_secondary_fits']}
            case={'path':str(task),'metadata':{'test_rows':report['test_rows'],'train_rows':report['training_rows'],
                'output_columns':publication['columns'],'metric':report['metric']},
                'input_sha256':{name:a.file_sha(task/name) for name in base.legacy.INPUTS}}
            plan={'archives':{'v33':archive_record()},
                'contracts':{key:{'path':str(contract_path),'sha256':a.file_sha(contract_path)}},
                'settings':settings,'cases':{'synthetic_'+kind:case},'provider':{'model':'mimo-v2.6-flash'}}
            atomic_path=HERE/'audit_v34_atomic_ensemble.py'
            self.assertEqual(a.DEPENDENCY_SHA256[str(atomic_path)],a.file_sha(atomic_path))
            out=a.audit_attempt(root,job,plan,base=base)
            self.assertTrue(out['full_run_qualification_performed'])
            self.assertEqual(out['binding'],{'attempt_id':key,'seed':seed,
                'archive_sha256':a.ARCHIVE_SHA256['v33'],'constructor_sha256':a.file_sha(contract_path)})
            for check in ('source_exact_archive','input_exact_manifest','split_exact_constructor',
                          'trained_publication_provenance','runtime_prediction_hash','prediction_contract',
                          'selected_ancestry_integrity','read_only_evidence_stable','research_evidence_integrity',
                          'exact_secondary_budget','delivered_secondary_fact_integrity','repair_provenance',
                          'ensemble_evidence_integrity','synchronous_sequential_execution'):
                self.assertTrue(out['checks'][check],(check,out['checks']))
            self.assertFalse(out['passed'])
            self.assertFalse(out['checks']['exact_live_provider_wire'])
            self.assertFalse(out['actual_llm_treatment']['passed'])
            self.assertEqual({k for k,v in out['checks'].items() if not v},
                {'planner_configuration','effective_config_exact_job','exact_live_provider_wire','llm_proposal_training_feedback'})
            self.assertIn('raw_before_v34_compact_wire_replay',out)


if __name__ == '__main__': unittest.main()
