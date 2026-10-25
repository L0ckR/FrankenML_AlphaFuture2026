"""Protocol safety and actual-treatment reporting on synthetic/mock evidence."""
import copy
import importlib.util
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock,patch

SPEC=importlib.util.spec_from_file_location('v22_protocol',Path(__file__).resolve().parents[1]/'scripts/run_v22_llm_selection.py')
m=importlib.util.module_from_spec(SPEC);SPEC.loader.exec_module(m)


def plan():
    return {'settings':dict(m.SETTINGS),'schedule':m.schedule(),
        'archives':{'current':{'path':'new.zip','sha256':'a'*64},'previous_v21':{'path':'old.zip','sha256':m.PREVIOUS_SHA}}}


class SelectionProtocolTests(unittest.TestCase):
    def test_exact_six_jobs_same_pool_per_case_disjoint_per_batch(self):
        jobs=m.schedule()
        self.assertEqual(len(jobs),6)
        self.assertEqual({(j['case'],j['arm']) for j in jobs},{(c,a) for c in m.CASES for a in m.ARMS})
        for batch in range(3):
            a,b=[j for j in jobs if j['batch']==batch]
            self.assertEqual(len(a['cpus']),8);self.assertFalse(set(a['cpus'])&set(b['cpus']))
        for case in m.CASES:self.assertEqual(len({tuple(j['cpus']) for j in jobs if j['case']==case}),1)
        self.assertEqual(m.SETTINGS,{'seconds':600,'trials':72,'threads':8,'memory_mb':32768,'seed':20261028,
            'llm_max_calls':8,'llm_max_tokens':48000,'llm_context_chars':18000,'secondary_fits':8,'policy':'portfolio'})

    def test_old_live_control_uses_exact_old_archive_and_keeps_live_audit(self):
        original=plan();projected,job=m.shadow(original,{'arm':'previous_v21_llm','case':m.CASES[0]})
        self.assertEqual(projected['archives']['current'],original['archives']['previous_v21'])
        self.assertEqual(job['arm'],'optuna_llm')
        self.assertEqual(original['archives']['current']['path'],'new.zip')
        projected,job=m.shadow(original,{'arm':'current_offline'})
        self.assertEqual(job['arm'],'optuna_offline')
        self.assertEqual(projected['archives']['current']['path'],'new.zip')

    def test_explicit_portfolio_environment_overrides_reused_optuna_helper(self):
        base=SimpleNamespace(clean_environment=Mock(return_value={'FRANKEN_POLICY':'optuna','FRANKEN_LLM':'1'}))
        result=m.environment(plan(),{'arm':'current_llm'},Path('.'),base)
        self.assertEqual(result['FRANKEN_POLICY'],'portfolio')
        self.assertEqual(result['FRANKEN_LLM'],'1')

    def test_resource_preflight_acknowledges_overcommit_but_rejects_low_available_ram(self):
        good={'total_mib':60824.,'available_mib':55418.,'affinity_cpus':list(range(16)),'physical_reservation_claimed':False}
        with patch.object(m,'host_resources',return_value=good):self.assertIs(m.resource_preflight(),good)
        with patch.object(m,'host_resources',return_value={**good,'available_mib':32000.}),self.assertRaisesRegex(ValueError,'memory ceiling'):m.resource_preflight()
        with patch.object(m,'host_resources',return_value={**good,'affinity_cpus':list(range(8))}),self.assertRaisesRegex(ValueError,'CPU'):m.resource_preflight()

    def test_reader_default_policy_verified_without_importing_agent(self):
        base=SimpleNamespace(legacy=SimpleNamespace(release_files=lambda _: {'frankenml_config.py':b'policy: str = "portfolio"\nx=os.environ.get("FRANKEN_POLICY", "portfolio")'}))
        self.assertEqual(m.default_policy('unused',base),'portfolio')
        base.legacy.release_files=lambda _: {'frankenml_config.py':b'policy: str = "optuna"'}
        with self.assertRaisesRegex(ValueError,'default policy'):m.default_policy('unused',base)

    def test_selection_weight_is_measured_not_required_for_technical_pass(self):
        raw={'checks':{'optuna_enabled':False,'full_refit_complete':True},'report':{'policy':'portfolio'},
            'llm_audit':{'provider_success_observed':True,'trained_llm_trials':2,'novel_relative_to_observed_builtin_trials':2,
                'generated_feature_trained_trials':1,'changed_generated_feature_trained_trials':1},
            'activity':{'selected_llm_provenance':{'any_llm_provenance_weight':0.,'verified_llm_code_weight':0.}}}
        base=SimpleNamespace(agent_evidence=lambda *args:copy.deepcopy(raw))
        result=m.agent_evidence(plan(),{'arm':'current_llm'},Path('.'),base)
        self.assertTrue(all(result['checks'].values()))
        self.assertTrue(result['activity']['trained_llm_treatment_received'])
        self.assertEqual(result['activity']['selected_llm_provenance']['any_llm_provenance_weight'],0.)
        self.assertNotIn('optuna_enabled',result['checks'])
        self.assertEqual(result['activity']['generated_feature_trained_trials'],1)
        for change in ({'provider_success_observed':False},{'trained_llm_trials':0},{'novel_relative_to_observed_builtin_trials':0}):
            original=copy.deepcopy(raw);original['llm_audit'].update(change)
            base.agent_evidence=lambda *args:copy.deepcopy(original)
            self.assertFalse(m.agent_evidence(plan(),{'arm':'current_llm'},Path('.'),base)['activity']['trained_llm_treatment_received'])

    def test_incorrect_policy_remains_a_failure(self):
        base=SimpleNamespace(agent_evidence=lambda *args:{'checks':{'optuna_enabled':True},'report':{'policy':'optuna'},'llm_audit':{},'activity':{}})
        result=m.agent_evidence(plan(),{'arm':'current_llm'},Path('.'),base)
        self.assertFalse(result['checks']['requested_portfolio_policy'])

    def test_all_six_completion_barrier_before_array_or_prediction_read(self):
        base=SimpleNamespace(completed=Mock(side_effect=ValueError('missing sixth receipt')))
        with patch.object(m,'verify',return_value=(plan(),base)),patch('numpy.load') as load:
            with self.assertRaisesRegex(ValueError,'sixth'):m.evaluate(SimpleNamespace(protocol=Path('unrun.json')))
            load.assert_not_called()

    def test_assigned_live_win_without_training_not_called_llm_win(self):
        off={'passed':True,'outer_metrics':{'macro_f1':.6}}
        live={'passed':True,'outer_metrics':{'macro_f1':.7},'activity':{'trained_llm_treatment_received':False}}
        self.assertEqual(m.compare(live,off)['outcome'],'win')
        self.assertFalse(m.compare(live,off,llm_required=True)['available'])
        live['activity']['trained_llm_treatment_received']=True
        self.assertEqual(m.compare(live,off,llm_required=True)['outcome'],'win')
        live['passed']=False
        self.assertFalse(m.compare(live,off)['available'])

    def test_cpu_pool_lease_prevents_overlapping_direct_attempts(self):
        import fcntl
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'comparison_plan.json';path.write_text('{}')
            with (Path(tmp)/'.cpu_pool_0.lock').open('a') as lease:
                fcntl.flock(lease.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
                with patch.object(m,'verify',return_value=(plan(),None)),patch.object(m,'run_attempt') as launch:
                    with self.assertRaises(BlockingIOError):m.run(SimpleNamespace(protocol=path,case=m.CASES[0],arm=m.ARMS[0]))
                    launch.assert_not_called()

    def test_suite_preserves_failed_attempts_without_retry(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'comparison_plan.json';path.write_text('{}');p=plan()
            calls=[]
            def launch(command,cwd):
                calls.append(command);case=command[command.index('--case')+1];arm=command[command.index('--arm')+1]
                file=Path(tmp)/'runs'/arm/case/'harness_receipt.json';file.parent.mkdir(parents=True);file.write_text('{"completed":true,"passed":false}')
                return SimpleNamespace(wait=lambda:1)
            writes=[]
            base=SimpleNamespace(write_new=lambda path,value:writes.append((path,value)),legacy=SimpleNamespace(utc=lambda:'now'),job_id=lambda j:j['arm']+'/'+j['case'],completed=Mock())
            with patch.object(m,'verify',return_value=(p,base)),patch.object(m,'resource_preflight',return_value={}),patch.object(m.subprocess,'Popen',side_effect=launch):
                self.assertEqual(m.suite(SimpleNamespace(protocol=path)),0)
            self.assertEqual(len(calls),6);base.completed.assert_called_once()
            self.assertTrue(writes[-1][1]['all_six_attempts_completed'])


if __name__=='__main__':unittest.main()
