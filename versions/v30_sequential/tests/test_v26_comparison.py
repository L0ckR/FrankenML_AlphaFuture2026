import copy
import importlib.util
import json
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch, Mock
import zipfile

ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('v26_comparison',ROOT/'scripts/run_v26_comparison.py')
r=importlib.util.module_from_spec(spec);spec.loader.exec_module(r)


class ProtocolTests(unittest.TestCase):
    def test_sixteen_jobs_counterbalance_same_case_cpu_pool(self):
        jobs=r.schedule()
        self.assertEqual(len(jobs),16)
        self.assertEqual(len({(j['arm'],j['case']) for j in jobs}),16)
        for name in r.CASES:
            subset=[j for j in jobs if j['case']==name]
            self.assertEqual(len({tuple(j['cpus']) for j in subset}),1)
            self.assertEqual({j['arm'] for j in subset},set(r.ARMS))
        for batch in range(8):
            selected=[j for j in jobs if j['batch']==batch]
            self.assertEqual(len(selected),2)
            self.assertFalse(set(selected[0]['cpus'])&set(selected[1]['cpus']))
        for wave in range(4):
            self.assertEqual({j['arm'] for j in jobs if j['batch']%4==wave},set(r.ARMS))

    def test_exact_caps_context_and_execution_ignore_ambient_values(self):
        plan={'arm_context':r.ARM_CONTEXT,'provider':{'provider_headers':'opencode_go'}}
        provider={'OPENAI_API_KEY':'never_saved','OPENAI_MODEL':r.MODEL,'OPENAI_BASE_URL':'https://example.org/v1'}
        with patch.dict(os.environ,{'FRANKEN_LLM_CONTEXT_CHARS':'9','FRANKEN_LLM_CONTEXT_TOKENS':'10',
            'FRANKEN_MAX_TRIALS':'1','FRANKEN_LLM_MAX_CALLS':'0','OPENAI_MODEL':'wrong'}):
            for arm in r.ARMS:
                env=r.environment(plan,Path('/tmp/v26synthetic'),arm,provider_env=provider)
                self.assertTrue(all(env[k]==v for k,v in r.REQUESTED_CAPS.items()))
                self.assertEqual(env['FRANKEN_SECONDS'],'3600')
                self.assertEqual(env['FRANKEN_MEMORY_MB'],'24576')
                self.assertEqual(env['FRANKEN_LLM_EXECUTION'],r.ARM_MODE[arm]['execution'])
                self.assertEqual(env['OPENAI_MODEL'],r.MODEL)
                self.assertFalse(set(r.ARM_CONTEXT[arm]['unset_environment'])&env.keys())

    def test_constructor_environment_has_no_credentials_or_aliases(self):
        with patch.dict(os.environ,{'OPENAI_API_KEY':'secret','FRANKEN_LLM_API_KEY':'secret'}):
            env=r.environment({'arm_context':r.ARM_CONTEXT,'provider':{'provider_headers':'opencode_go'}},Path('/tmp/toy'),'v26',constructor=True)
        self.assertFalse(any(k.startswith('OPENAI_') or 'API_KEY' in k for k in env))

    def test_archive_python_only_and_optional_exact_requirements(self):
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/'candidate.zip'
            for extra,passes in [({},True),({'requirements.txt':(ROOT/'official/requirements.txt').read_bytes()},True),
                                 ({'metadata.json':b'{}'},False),({'requirements.txt':b'evil'},False)]:
                with zipfile.ZipFile(path,'w') as z:
                    z.writestr('solution.py','pass');z.writestr('frankenml_x.py','pass')
                    for name,value in extra.items():z.writestr(name,value)
                if passes:self.assertIn('solution.py',r.archive_files(path))
                else:
                    with self.assertRaises(ValueError):r.archive_files(path)

    @staticmethod
    def treatment_fixture():
        trial={'trial_id':'t3','origin':'llm','status':'ok','worker_started':True,'training_completed':True,
               'score':.5,'utility':.5,'evidence_audit':{'call':2}}
        events=[{'event':'request','call':4,'request_sha256':'h','evidence_summary':{'trial_evidence':[{'trial_id':'t3','score':.5,'status':'ok'}]}},
                {'event':'response','status':'ok','call':4,'request_sha256':'h','response_model':'real','response':{'decision':'keep'}}]
        audit={'provider_success_observed':True,'trained_claim_replay':[{'trial_id':'t3','passed':True}]}
        return [trial],events,audit

    def test_actual_feedback_requires_trained_proposal_and_valid_later_reply(self):
        trials,events,audit=self.treatment_fixture()
        self.assertTrue(r.treatment_audit(trials,events,audit)['passed'])
        for mutation in ('missing_reply','earlier','wrong_score','no_training','unverified','status_only'):
            t,e,a=copy.deepcopy((trials,events,audit))
            if mutation=='missing_reply':e.pop()
            if mutation=='earlier':t[0]['evidence_audit']['call']=4
            if mutation=='wrong_score':e[0]['evidence_summary']['trial_evidence'][0]['score']=.6
            if mutation=='no_training':t[0]['training_completed']=False
            if mutation=='unverified':a['trained_claim_replay'][0]['passed']=False
            if mutation=='status_only':e[0]['evidence_summary']['trial_evidence'][0].pop('score')
            with self.subTest(mutation=mutation):self.assertFalse(r.treatment_audit(t,e,a)['passed'])

    def test_normalization_never_averages_incompatible_raw_metrics(self):
        def row(v,metric):return {'passed':True,'outer_metrics':{metric:v}}
        self.assertAlmostEqual(r.normalized_gain(row(90,'rmse'),row(100,'rmse'),'rmse')['gain'],.1)
        self.assertAlmostEqual(r.normalized_gain(row(.91,'macro_f1'),row(.9,'macro_f1'),'macro_f1')['gain'],.1)
        self.assertEqual(r.normalized_gain(row(1,'macro_f1'),row(1,'macro_f1'),'macro_f1')['gain'],0)
        self.assertFalse(r.normalized_gain({'passed':False},row(1,'rmse'),'rmse')['available'])

    @staticmethod
    def quality_rows():
        rows=[]
        for name in r.CASES:
            arms={arm:{'passed':True,'activity':{'actual_llm_treatment':{'passed':True}}} for arm in r.ARMS}
            rows.append({'case':name,'arms':arms,'normalized_error_gain_vs_v25':{
                arm:{'available':True,'gain':.1 if arm=='v26' else 0} for arm in r.ARMS}})
        return rows

    def test_one_global_winner_and_no_selected_weight_gate(self):
        result=r.global_selection(self.quality_rows())
        self.assertEqual(result['single_winner'],'v26');self.assertFalse(result['per_dataset_routing'])
        self.assertFalse(result['selection_llm_lineage_weight_requirement'])

    def test_missing_treatment_or_failed_case_cannot_win(self):
        for field in ('technical','treatment'):
            rows=self.quality_rows()
            if field=='technical':rows[0]['arms']['v26']['passed']=False
            else:rows[0]['arms']['v26']['activity']['actual_llm_treatment']['passed']=False
            self.assertEqual(r.global_selection(rows)['global_winners'],[])
        with self.assertRaises(ValueError):r.global_selection(self.quality_rows()[:3])

    def test_control_recommendation_is_separate_from_new_winner(self):
        rows=self.quality_rows()
        for row in rows:row['normalized_error_gain_vs_v25']['v26']['gain']=0
        result=r.global_selection(rows)
        self.assertEqual(result['recommended_arm'],r.CONTROL);self.assertEqual(result['global_winners'],[])
        for row in rows:row['arms'][r.CONTROL]['activity']['actual_llm_treatment']['passed']=False
        self.assertIsNone(r.global_selection(rows)['recommended_arm'])

    def test_positive_ties_use_predeclared_global_priority(self):
        rows=self.quality_rows()
        for row in rows:row['normalized_error_gain_vs_v25']['v22']['gain']=.1
        result=r.global_selection(rows)
        self.assertIsNone(result['single_winner']);self.assertEqual(set(result['global_winners']),{'v26','v22'})
        self.assertEqual(result['recommended_arm'],'v26')

    def test_context_missing_init_budget_is_valid_but_real_overflow_fails(self):
        summary={'window_tokens':65536,'reply_reserve_tokens':8192,'template_overhead_reserved_tokens':1024,
            'explicit_payload_char_cap':None,'tokenizer_reference':'Qwen/Qwen3.8-27B','runtime_downloads':False,'server_output_limit_set':False}
        measurement={'fits':True,'window_tokens':65536,'system_tokens':1000,'content_tokens':55320,
            'input_tokens':57344,'total_budgeted_tokens':65536,'template_overhead_reserved_tokens':1024,
            'reserved_response_tokens':8192,'packing_slack_tokens':0,'explicit_payload_char_cap':None,
            'server_template_exact':False,'server_output_limit_set':False,'token_count_method':'qwen3.8_reference_bpe',
            'text_token_count_exact_for_reference':True}
        events=[{'event':'configuration'},{'event':'request','call':1,'context_budget':measurement}]
        source='self._log("configuration", {"model": self.model})'
        for arm in ('v25_control','v26'):
            self.assertTrue(r.context_audit(arm,r.ARM_CONTEXT[arm]['environment'],{'context_budget':summary},events,source)['passed'])
        for key in ('content_tokens','input_tokens','total_budgeted_tokens'):measurement[key]+=1
        self.assertFalse(r.context_audit('v26',r.ARM_CONTEXT['v26']['environment'],{'context_budget':summary},events,source)['passed'])

    @staticmethod
    def publication_fixture(folder):
        task=Path(folder)/'task';work=task/'work';fit=work/'trials/t0';fit.mkdir(parents=True)
        csv=task/'submission.csv';csv.write_text('id,y\n0,1\n')
        record={'status':'ok','worker_started':True,'training_completed':True,'path':str(fit),
                'purpose':'primary_search','actual_training_rows':10,'actual_validation_rows':2}
        (fit/'evidence.json').write_text(json.dumps(record))
        member={'trial_id':'t0','weight':1.,'full_data_refit':False,'fit_evidence_sha256':r.sha(fit/'evidence.json')}
        state={'trained_prediction':True,'source':'selected_validation_models','members':[member],
            'csv_sha256':r.sha(csv),'csv_bytes':csv.stat().st_size,'rows':1,'columns':['id','y'],'full_refit_complete':False,
            'schema_version':1,'run_id':'synthetic','artifact_path':str(csv.resolve()),'refits_successful':0}
        state['state_sha256']=r.canonical_sha(state)
        (work/'submission_state.json').write_text(json.dumps(state))
        (work/'refit_plan.json').write_text(json.dumps({'status':'validation_models_fallback_no_complete_selection'}))
        projection={k:state[k] for k in ('run_id','source','trained_prediction','artifact_path','csv_bytes','csv_sha256','refits_successful','full_refit_complete')}
        projection.update(verified=True,submission_ready=True,reason='ok',selected_trial_ids=['t0'],selected_models=1)
        return task,work,{'selection':{'members':[{'trial_id':'t0','weight':1.}]}},{'submission_provenance':projection},{'metadata':{'test_rows':1,'train_rows':12,'output_columns':['id','y']}}

    def test_honest_whole_trained_fallback_is_valid_for_any_arm(self):
        with tempfile.TemporaryDirectory() as folder:
            args=self.publication_fixture(folder);result=r.publication_audit(*args)
            self.assertTrue(result['passed']);self.assertFalse(result['full_refit_complete'])
            self.assertTrue(result['trained_validation_fallback'])

    def test_prior_wrong_composition_and_forged_fit_cannot_pass_publication(self):
        for mutation in ('prior','composition','fit_hash','no_training','csv'):
            with self.subTest(mutation=mutation),tempfile.TemporaryDirectory() as folder:
                task,work,report,runtime,case=self.publication_fixture(folder)
                state=json.loads((work/'submission_state.json').read_text())
                if mutation=='prior':state['source']='emergency_prior';state['trained_prediction']=False
                if mutation=='composition':report['selection']['members'][0]['trial_id']='different'
                if mutation=='fit_hash':state['members'][0]['fit_evidence_sha256']='wrong'
                if mutation=='no_training':
                    p=work/'trials/t0/evidence.json';value=json.loads(p.read_text());value['training_completed']=False
                    p.write_text(json.dumps(value));state['members'][0]['fit_evidence_sha256']=r.sha(p)
                if mutation=='csv':(task/'submission.csv').write_text('id,y\n0,2\n')
                state['state_sha256']=r.canonical_sha({k:v for k,v in state.items() if k!='state_sha256'})
                (work/'submission_state.json').write_text(json.dumps(state))
                self.assertFalse(r.publication_audit(task,work,report,runtime,case)['passed'])

    def test_diagnostic_metric_keeps_audit_failure_but_rejects_untrained_output(self):
        keys=('report_exists','runtime_exists','source_exact_archive','input_exact_manifest',
              'submission_verified','runtime_prediction_hash','prediction_contract','trained_publication_provenance')
        receipt={'passed':False,'checks':{**dict.fromkeys(keys,True),'llm_evidence_integrity':False}}
        evidence={'publication_audit':{'passed':True}}
        self.assertTrue(r.diagnostic_scoring_allowed(receipt,evidence));self.assertFalse(receipt['passed'])
        receipt['checks']['trained_publication_provenance']=False
        self.assertFalse(r.diagnostic_scoring_allowed(receipt,evidence))

    def test_outer_load_cannot_precede_complete_receipt_barrier(self):
        args=SimpleNamespace(protocol=Path('/tmp/nonexistent/v26.json'))
        base=SimpleNamespace(write_new=Mock())
        with patch.object(r,'verify',return_value=({},base)),patch.object(r,'completed',side_effect=ValueError('missing receipt')),patch('numpy.load') as load:
            with self.assertRaisesRegex(ValueError,'missing receipt'):r.evaluate(args)
            load.assert_not_called();base.write_new.assert_not_called()

    def test_real_receipt_barrier_requires_all_sixteen_and_rejects_mutation(self):
        _,base=r.helpers()
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);protocol=root/'plan.json';protocol.write_text('{}')
            plan={'schedule':r.schedule(),'attempt_count':16,'archives':{a:{'sha256':a} for a in r.ARMS}}
            def save(job):
                directory=root/'runs'/base.job_id(job);directory.mkdir(parents=True)
                (directory/'evidence.json').write_text('{}')
                value={'completed':True,'job':job,'plan_sha256':r.sha(protocol),'outer_labels_opened':False,
                    'retry_or_fallback':False,'passed':True,'checks':{'synthetic':True},
                    'prediction_path':None,'prediction_sha256':None,'archive':plan['archives'][job['arm']],
                    'artifact_sha256':base.artifacts(directory)}
                (directory/'harness_receipt.json').write_text(json.dumps(value))
                return directory
            for job in plan['schedule'][:-1]:save(job)
            with self.assertRaises(FileNotFoundError):r.completed(protocol,plan,base)
            directory=save(plan['schedule'][-1])
            self.assertEqual(len(r.completed(protocol,plan,base)),16)
            (directory/'evidence.json').write_text('{"changed":true}')
            with self.assertRaisesRegex(ValueError,'artifacts changed'):r.completed(protocol,plan,base)

    def test_exclusive_evaluation_marker_precedes_any_label_access(self):
        _,base=r.helpers()
        with tempfile.TemporaryDirectory() as folder:
            protocol=Path(folder)/'plan.json';protocol.write_text('{}')
            (Path(folder)/'evaluation_started.json').write_text('{}')
            plan={'archives':{a:{'sha256':a} for a in r.ARMS}}
            with patch.object(r,'verify',return_value=(plan,base)),patch.object(r,'completed',return_value={}),patch('numpy.load') as load:
                with self.assertRaises(FileExistsError):r.evaluate(SimpleNamespace(protocol=protocol))
                load.assert_not_called()

    def test_launch_provider_mismatch_precedes_process_and_launch_artifacts(self):
        args=SimpleNamespace(protocol=Path('/tmp/nonexistent/v26.json'),phase='all',resume=False,credentials_env_file=Path('/private'))
        with patch.object(r,'verify',return_value=({'provider':{'model':'different'}},None)),patch.object(r,'credential_environment',return_value={}),patch.object(r,'public_provider_identity',return_value={'model':r.MODEL}),patch.object(r.subprocess,'Popen') as popen:
            with self.assertRaisesRegex(ValueError,'provider differs'):r.launch(args)
            popen.assert_not_called()


if __name__=='__main__':unittest.main()
