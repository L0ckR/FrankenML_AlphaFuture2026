"""End-to-end synthetic saved JSON fixtures; no model, prediction or label files."""
import copy
import hashlib
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

SPEC=importlib.util.spec_from_file_location('v21_combined_reader',Path(__file__).resolve().parents[1]/'scripts/summarize_v21_pilot_results.py')
m=importlib.util.module_from_spec(SPEC);SPEC.loader.exec_module(m)


def write(path,value):
    path.parent.mkdir(parents=True,exist_ok=True);raw=json.dumps(value,sort_keys=True).encode();path.write_bytes(raw)
    return hashlib.sha256(raw).hexdigest()
def read(path):return json.loads(path.read_text())
def hashed(path):return hashlib.sha256(path.read_bytes()).hexdigest()


class CombinedReportTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup);self.root=Path(self.tmp.name).resolve()
        self.primary=self.root/'primary';self.compat=self.root/'compat';self.supp=self.root/'supplement'
        self.pp=self.primary/'comparison_plan.json';self.cp=self.compat/'followup_plan.json'
        self.metric={c:'rmse' if c in m.CASES[::3] else 'macro_f1' for c in m.CASES}
        self.jobs=[{'case':c,'arm':a,'seed':20261028} for c in m.CASES for a in (*m.CORE,*((m.OLD,) if c in m.CASES[:2] else ()))]
        self.p={'profile':'quick','scope':'quick','attempt_count':18,'schedule':self.jobs,
            'settings':{'seconds':300,'threads':8,'memory_mb':32768,'trials':200,'seed':20261028},
            'cases':{c:{'metadata':{'metric':self.metric[c]}} for c in m.CASES},
            'archives':{'current':{'sha256':'b'*64}},'runtime_seal':{'sha256':'c'*64},'deps_path':'not opened',
            'current_agent_policy':'optuna','previous_control_policy':'portfolio'}
        psha=write(self.pp,self.p)
        self.c={**self.p,'attempt_count':4,'schedule':[j for j in self.jobs if j['arm']=='lightautoml'],
            'parent_protocol':str(self.pp),'parent_protocol_sha256':psha}
        write(self.cp,self.c)
        self.groups=[];self.results=[]
        for planpath,plan,isprimary in ((self.pp,self.p,True),(self.cp,self.c,False)):
            group={};published={}
            for index,job in enumerate(plan['schedule']):
                name,arm=job['case'],job['arm'];key=m.job_id(job);d=planpath.parent/'runs'/key
                failed=isprimary and ((arm=='lightautoml' and name in m.CASES[:2]) or (arm=='optuna_llm' and name in m.REPAIRS))
                badcheck=m.REPAIRS[name] if arm=='optuna_llm' and name in m.REPAIRS else 'backend_checks_passed'
                checks={'model_ok':True,**({badcheck:False} if failed else {})}
                response=arm=='optuna_llm'
                audit={'passed':not(failed and badcheck=='llm_evidence_integrity'),'provider_success_observed':response,
                    'treatment_received':response,'real_responses':2 if response else 0,'trained_llm_trials':1 if response else 0}
                evidence={'split':{'same_common_partitions':True},'research_audit':{'passed':not(failed and badcheck=='research_evidence_integrity')},'llm_audit':audit,
                    'activity':{'primary_attempts':7,'primary_successful':5,'provider_success_observed':response,'treatment_received':response,
                        'llm_usage':{'calls_attempted':3 if response else 0,'http_successful_calls':2 if response else 0,'successful_calls':2 if response else 0},
                        'parameter_tuning':{'asked':4,'optimizer':'optuna_tpe','startup_random_trials_per_study':8},
                        'selected_llm_provenance':{'direct_llm_weight':0.,'any_llm_provenance_weight':.5}}}
                evidence_sha=write(d/'evidence.json',evidence)
                predsha=hashlib.sha256(key.encode()).hexdigest()
                if name=='banknote_authentication' and arm in ('optuna_llm','optuna_offline'):predsha='d'*64
                receipt={'completed':True,'job':job,'plan_sha256':hashed(planpath),'checks':checks,'passed':not failed,
                    'outer_labels_opened':False,'retry_or_fallback':False,'completed_utc':'2026-10-22T13:00:00+00:00',
                    'prediction_path':str(d/'task/submission.csv'),'prediction_sha256':predsha,'error':'synthetic failure' if failed else None,
                    'artifact_sha256':{'evidence.json':evidence_sha,'task/submission.csv':predsha},
                    'resource_usage':{'supervised_wall_seconds':42.5},'wall_seconds_including_audit':43.}
                if arm=='lightautoml' and failed:
                    receipt['backend_failure']={'stage':'search_refit_prediction','type':'TypeError','message':'synthetic category error'}
                receipt_sha=write(d/'harness_receipt.json',receipt)
                group[key]={'receipt':receipt,'receipt_sha256':receipt_sha,'evidence':evidence,'evidence_sha256':evidence_sha,
                    'receipt_path':str(d/'harness_receipt.json'),'evidence_path':str(d/'evidence.json')}
                metric=self.metric[name];score=.6+index*.001 if metric=='macro_f1' else 3.+index*.01
                published[key]={'receipt_sha256':receipt_sha,'prediction_sha256':predsha,'passed_pre_outer':not failed,'passed':not failed,
                    'outer_metrics':{metric:score} if not failed else {},'error':None,'failed_checks':[k for k,v in checks.items() if not v]}
            self.groups.append(group);self.results.append(published)
            cases=([{'case':name,'metric':self.metric[name],'arms':{arm:v for key,v in published.items() for arm,n in [key.split('/')] if n==name}} for name in m.CASES] if isprimary else
                [{'case':name,'metric':self.metric[name],**published['lightautoml/'+name]} for name in m.CASES])
            flag='all_cohort_attempts_completed_before_labels' if isprimary else 'all_four_attempts_completed_before_labels'
            write(planpath.parent/'evaluation_started.json',{'started_utc':'2026-10-22T14:00:00+00:00','plan_sha256':hashed(planpath),flag:True,
                'receipt_sha256':{k:r['receipt_sha256'] for k,r in group.items()}})
            write(planpath.parent/'comparison.json',{'plan_sha256':hashed(planpath),'attempt_count':len(group),flag:True,'cases':cases,'settings':plan['settings']})
        self.targets={}
        for name,gate in m.REPAIRS.items():
            live=self.groups[0]['optuna_llm/'+name];off=self.groups[0]['optuna_offline/'+name]
            corrected={**live['evidence']['llm_audit'],'passed':True}
            audit={'passed':True,'research_audit':{'passed':True},'llm_audit':corrected,
                'original_receipt_sha256':live['receipt_sha256'],'original_evidence_sha256':live['evidence_sha256'],
                'models_or_api_called':False,'outer_labels_or_predictions_read':False,'original_passed':False,
                'supplement_is_posthoc_technical_repair':True,'original_failed_checks':[gate],
                'original_research_audit':live['evidence']['research_audit'],'original_llm_audit':live['evidence']['llm_audit'],
                'input_json_sha256':{live['evidence_path']:live['evidence_sha256']}}
            auditpath=self.supp/(name+'_audit.json');auditsha=write(auditpath,audit)
            self.targets[name]={'case':self.p['cases'][name],'original_failed_check':gate,
                'receipts':{a:{k:r[k] for k in ('receipt_path','receipt_sha256','evidence_path','evidence_sha256')} for a,r in [('optuna_llm',live),('optuna_offline',off)]},
                'audit_path':str(auditpath),'audit_sha256':auditsha,'prediction_sha256':live['receipt']['prediction_sha256'],
                'mode':'copy_identical_prediction' if name=='banknote_authentication' else 'score_existing_prediction_once'}
        self.splan={'primary_plan':str(self.pp),'primary_plan_sha256':hashed(self.pp),'compat_plan':str(self.cp),'compat_plan_sha256':hashed(self.cp),
            'required_completed_attempts':22,'models_retrained':False,'original_receipts_or_comparison_replaced':False,
            'frozen_before_any_outer_evaluation':True,'targets':self.targets}
        write(self.supp/'supplement_plan.json',self.splan)
        write(self.supp/'supplement_evaluation_started.json',{'started_utc':'2026-10-22T15:00:00+00:00','plan_sha256':hashed(self.supp/'supplement_plan.json'),
            'all22_completed_before_supplement':True,'receipt_sha256':[{k:r['receipt_sha256'] for k,r in g.items()} for g in self.groups]})
        rows=[]
        for name,target in self.targets.items():
            identical=name=='banknote_authentication'
            rows.append({'case':name,'metric':self.metric[name],'original_primary_passed':False,'prediction_sha256':target['prediction_sha256'],
                'audit_sha256':target['audit_sha256'],'supplement_passed':True,'error':None,
                'outer_metrics':self.results[0]['optuna_offline/'+name]['outer_metrics'] if identical else {'rmse':2.8},
                'derivation':'derived_by_identical_prediction_bytes' if identical else 'same_existing_prediction_scored_once_after_full_corrected_audit',
                'outer_labels_read':not identical,**({'prediction_files_read':False} if identical else {})})
        self.sresult={'plan_sha256':hashed(self.supp/'supplement_plan.json'),'posthoc_technical_repair':True,
            'original_primary_failures_unchanged':True,'model_or_prediction_changes':False,
            'primary_comparison_sha256':hashed(self.primary/'comparison.json'),'compat_comparison_sha256':hashed(self.compat/'comparison.json'),'cases':rows}
        write(self.supp/'supplement_comparison.json',self.sresult)

    def summary(self):return m.summarize(self.primary,self.compat,self.supp)

    def test_complete_hash_chain_retains_original_failures_and_separate_corrections(self):
        result=self.summary()
        self.assertEqual((result['original_technical_passed'],result['original_technical_failed']),(14,4))
        self.assertEqual((result['compatibility_technical_passed'],result['posthoc_audit_corrections']),(4,2))
        original=result['cases'][0]
        self.assertFalse(original['original18']['lightautoml']['technical_passed'])
        self.assertIsNone(original['original18']['lightautoml']['metric_value'])
        self.assertTrue(original['lightautoml_compatibility4']['quality_passed'])
        self.assertEqual(original['original18']['lightautoml']['backend_failure']['type'],'TypeError')
        bank=result['cases'][2]
        self.assertFalse(bank['original18']['optuna_llm']['technical_passed'])
        self.assertTrue(bank['posthoc_llm_audit']['corrected_technical_passed'])
        self.assertEqual(bank['reported_llm_vs_offline']['outcome'],'tie')
        self.assertEqual(bank['original_llm_vs_offline']['outcome'],'unavailable_due_to_failed_attempt')
        self.assertFalse(result['original_failures_replaced'])
        self.assertNotIn('aggregate_score',result)

    def test_minmax_direction_and_activity_from_published_only(self):
        result=self.summary();grid=result['cases'][3]
        self.assertEqual(grid['reported_metric_range']['minimum'],2.8)
        self.assertEqual(grid['reported_metric_range']['best_arms'],['current_llm'])
        self.assertEqual(grid['reported_llm_vs_offline']['outcome'],'win')
        self.assertEqual(grid['table']['current_llm']['activity']['execution_wall_seconds'],42.5)
        self.assertEqual(grid['table']['current_llm']['activity']['api_attempts'],3)
        self.assertIsNone(grid['table']['current_llm']['activity']['optuna_sampling_after_startup_proven'])
        self.assertFalse(result['execution_policy']['archive_defaults_tested'])
        self.assertNotIn(m.OLD,grid['table'])

    def test_only_json_is_read_and_predictions_need_not_exist(self):
        original=Path.read_bytes
        def guarded(path):
            self.assertEqual(path.suffix,'.json')
            return original(path)
        with patch.object(Path,'read_bytes',guarded):self.summary()
        self.assertFalse(any(self.root.rglob('*.csv')))
        for suffix in ('csv','npz','pkl','jsonl'):
            with self.assertRaisesRegex(ValueError,'ordinary saved JSON'):m.load(self.root/('forbidden.'+suffix),{})

    def test_missing22_blocks_any_quality_publication_read(self):
        (self.compat/'runs/lightautoml/grid_stability/harness_receipt.json').unlink()
        real=m.load
        def guarded(path,sources):
            self.assertNotEqual(Path(path).name,'comparison.json')
            self.assertNotEqual(Path(path).name,'supplement_comparison.json')
            return real(path,sources)
        with patch.object(m,'load',side_effect=guarded),self.assertRaises(FileNotFoundError):self.summary()

    def test_receipt_bound_evidence_tamper_is_rejected(self):
        write(self.primary/'runs/optuna_llm/original_regression/evidence.json',{'changed':True})
        with self.assertRaisesRegex(ValueError,'evidence changed'):self.summary()

    def test_evaluation_receipt_chain_and_all22_timing_required(self):
        path=self.compat/'evaluation_started.json';old=read(path)
        for change in ({'receipt_sha256':{}},{'started_utc':'2026-10-22T12:00:00+00:00'}):
            with self.subTest(change=change):
                write(path,{**old,**change})
                with self.assertRaises(ValueError):self.summary()
        write(path,old)

    def test_comparison_mutation_is_caught_by_supplement_binding(self):
        path=self.primary/'comparison.json';value=read(path)
        value['cases'][0]['arms']['optuna_offline']['outer_metrics']['rmse']=.1
        write(path,value)
        with self.assertRaisesRegex(ValueError,'comparison hash chain'):self.summary()

    def test_missing_or_duplicated_compat_attempt_rejected(self):
        value=read(self.cp);value['schedule'][-1]=value['schedule'][0];write(self.cp,value)
        with self.assertRaisesRegex(ValueError,'four compatibility'):self.summary()

    def test_corrected_audit_content_hash_mismatch_rejected(self):
        path=self.supp/'grid_stability_audit.json';value=read(path);value['llm_audit']['real_responses']=999;write(path,value)
        with self.assertRaisesRegex(ValueError,'saved corrected audit'):self.summary()

    def test_copy_metric_cannot_diverge_from_identical_prediction_control(self):
        path=self.supp/'supplement_comparison.json';value=read(path);value['cases'][0]['outer_metrics']={'macro_f1':1.};write(path,value)
        with self.assertRaisesRegex(ValueError,'identical prediction'):self.summary()

    def test_untrusted_failure_strings_are_redacted(self):
        self.assertNotIn('secret',m.clean('oc_sk_secret Bearer secret'))
        self.assertNotIn('abc',m.clean('sk-abc'))

    def test_no_llm_response_not_called_llm_win_even_with_assigned_gain(self):
        live={'quality_passed':True,'metric_value':2.,'activity':{'provider_success_observed':False}}
        offline={'quality_passed':True,'metric_value':3.}
        self.assertEqual(m.delta(live,offline,'rmse')['outcome'],'win')
        self.assertEqual(m.delta(live,offline,'rmse',True)['outcome'],'unavailable_without_llm_response')
        self.assertEqual(m.extrema({'a':live,'b':offline},'rmse')['best_arms'],['a'])
        self.assertEqual(m.extrema({'a':live,'b':offline},'macro_f1')['best_arms'],['b'])


if __name__=='__main__':unittest.main()
