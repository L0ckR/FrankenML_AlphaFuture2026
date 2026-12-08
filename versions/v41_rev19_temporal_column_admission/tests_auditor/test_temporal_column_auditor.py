"""Independent exact-release admission cases; no API, estimator or data-array reads."""
from pathlib import Path
import ast, copy, hashlib, importlib.util, json, unittest, zipfile
from unittest.mock import patch
ROOT = Path(__file__).resolve().parents[3]
def load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT/'scripts'/f'{name}.py')
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module); return module
A = load('audit_v41_rev19_tools')
OLD = load('audit_v41_rev18_tools')
WORK = ROOT/'experiments/v41_rev14_three_hour_20261026/comparison_three_hour/runs/s20261028/v41/original_regression/task/frankenml_runs/20261025T234937_a3f76ad365944bfc9758a91806b3bf02'

class TemporalColumnAuditTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.context = A.consumer_module().archive_modules(A.ARCHIVE_PATH, A.ARCHIVE_SHA256['v41'])
        _, cls.planner = cls.context.__enter__()
        import frankenml_candidates
        cls.candidates = frankenml_candidates
    @classmethod
    def tearDownClass(cls): cls.context.__exit__(None, None, None)
    def setUp(self):
        self.network = patch('socket.socket', side_effect=AssertionError('network forbidden'))
        self.network.start(); self.addCleanup(self.network.stop)
    def profile(self): return {'target':'target', 'columns':['time','entity','kind','x','z'], 'n_features':5}
    def candidate(self): return {'family':'lightgbm', 'features':{'temporal_history':{'time_column':'time','keys':[['entity','kind']], 'smoothing':2.0}}}
    def audit(self, c, p=None): return self.planner.preflight_candidate_columns(c, self.profile() if p is None else p)
    def test_independent_label_only_role_rejects_forged_producer(self):
        p={'task':{'research_contract':'none'},'observed_facts':[], 'parent_ids':[], 'budget':{'max_new_candidates':1}}
        p['response_constraints']=self.planner._planner_response_constraints(p)
        p['response_constraints']['evidence_claims']=self.planner._evidence_claims_response_contract(p)
        self.assertTrue(A.typed_feature_response_contract_audit(p,self.planner)['passed'])
        for role in ('Target columns allowed', 'typed input reference, not provider-enforced response schema or a proposed experiment'):
            q=copy.deepcopy(p); q['response_constraints']['feature_controls']['role']=role
            with patch.object(self.planner,'_feature_control_contract',return_value=q['response_constraints']['feature_controls']):
                with self.assertRaisesRegex(ValueError,'validator_binding_or_role'): A.typed_feature_response_contract_audit(q,self.planner)
    def test_target_rejection_precedes_generated_or_incomplete_schema(self):
        features=[{'selected_columns':['target']}, {'drop_columns':['target']}, {'text_columns':['target']},
          {'fitted_transforms':{'numeric':[{'column':'target','kind':'winsorize'}]}},
          {'fitted_transforms':{'groups':[{'by':['entity'],'columns':['target']}]}},
          {'fitted_transforms':{'groups':[{'by':['target'],'columns':['x']}]}},
          {'pairwise':[['x','target']]}, {'category_interactions':[['kind','target']]},
          {'log_skew':['target']}, {'log_skewed':['target']}]
        for f in features:
            for mode in ('complete','incomplete','generated','request'):
                c=self.candidate(); c['features'].update(copy.deepcopy(f)); p=self.profile()
                if mode=='incomplete':p['n_features']=99
                if mode=='generated':c['feature_code']='def transform(X):\n return X.copy()\n'
                if mode=='request':c['feature_request']='derive an input feature'
                with self.subTest(feature=f,mode=mode),self.assertRaisesRegex(ValueError,'Target is label-only'):self.audit(c,p)
    def test_history_and_cleaning_target_references_always_reject(self):
        for position in ('time','key','lag','cleaning'):
            for generated in (False,True):
                c=self.candidate(); h=c['features']['temporal_history']
                if position=='time':h['time_column']='target'
                elif position=='key':h['keys']=[['entity','target']]
                elif position=='lag':h['lag_columns']=['target']
                else:c['cleaning']={'columns':['target']}
                if generated:c['feature_request']='derive a column'
                with self.subTest(position=position,generated=generated),self.assertRaisesRegex(ValueError,'Target is label-only'):self.audit(c)
    def test_exact_known_history_names_and_raw_inputs_are_admitted(self):
        c=self.candidate(); c['features']['fitted_transforms']={'numeric':[{'column':'__history_0_mean','kind':'winsorize'}]}
        out=self.audit(c);self.assertEqual(out['status'],'validated');self.assertEqual(out['representation'],'raw_plus_temporal_schema')
        c['features']['fitted_transforms']['numeric'][0]['column']='__history_0_made_up'
        with self.assertRaisesRegex(ValueError,'Unknown requested feature'):self.audit(c)
    def test_history_columns_do_not_become_raw_cleaning_columns(self):
        c=self.candidate();c['cleaning']={'columns':['__history_0_mean']}
        with self.assertRaisesRegex(ValueError,'Unknown requested feature'):self.audit(c)
        c['cleaning']={'columns':['x']};self.assertEqual(self.audit(c)['status'],'validated')
    def test_auto_lag_deferral_is_exact_and_worker_guard_stays_strict(self):
        c=self.candidate();c['features']['temporal_history'].update(lag_columns='auto',lag_max_columns=2)
        c['features']['selected_columns']=['__history_0_lag1_previous']
        out=self.audit(c);self.assertEqual(out['status'],'deferred');self.assertEqual(out['reason'],'requires_actual_auto_lag_representation')
        c['features']['selected_columns']=['__history_0_lag2_previous']
        with self.assertRaisesRegex(ValueError,'Unknown requested feature'):self.audit(c)
        with self.assertRaisesRegex(ValueError,'Unknown requested feature'):
            self.candidates.validate_feature_column_references({'selected_columns':['__history_0_lag1_previous']},self.profile()['columns'])
    def test_collision_allocator_matches_exact_prior_algorithm(self):
        def old_names(columns,keys,lags,gap,trend):
            occupied=set(columns); result=[]
            for number in range(keys):
                stats=['mean','std','count','last_mean','cold_start']
                for i in range(lags): stats.extend(f'lag{i}_{s}' for s in ['previous','change','relative_change','missing'])
                if gap:stats.append('time_gap')
                if trend:stats.extend(['target_delta','target_slope'])
                names={}
                for statistic in stats:
                    name=f'__history_{number}_{statistic}'
                    while name in occupied:name+='_' 
                    occupied.add(name);names[statistic]=name
                result.append(names)
            return result
        raw=['x','__history_0_mean','__history_0_mean_','__history_1_lag1_previous','__history_2_target_slope']
        for keys in (1,2,3):
            for lags in range(5):
                for gap in (False,True):
                    for trend in (False,True):
                        self.assertEqual(self.candidates.temporal_history_feature_names(raw,keys,lags,include_time_gap=gap,include_target_trend=trend),old_names(raw,keys,lags,gap,trend))
    def test_collision_suffixed_name_is_known_but_no_prefix_allowlist(self):
        p=self.profile();p['columns']+=['__history_0_mean','__history_0_mean_'];p['n_features']=len(p['columns'])
        c=self.candidate();c['features']['selected_columns']=['__history_0_mean__'];self.assertEqual(self.audit(c,p)['status'],'validated')
        c['features']['selected_columns']=['__history_0_mean___']
        with self.assertRaisesRegex(ValueError,'Unknown requested feature'):self.audit(c,p)
    def test_saved_worker_failure_is_rejected_before_worker_without_rewriting(self):
        files=[WORK/'profile.json',WORK/'trials/t015_d42de344/candidate.json',WORK/'trials/t015_d42de344/evidence.json']
        before={str(p):p.read_bytes() for p in files}
        profile=json.loads(before[str(files[0])]);candidate=json.loads(before[str(files[1])]);evidence=json.loads(before[str(files[2])])
        original=copy.deepcopy(candidate)
        self.assertEqual(candidate['column_validation']['reason'],'requires_actual_temporal_representation')
        self.assertEqual(evidence['status'],'error');self.assertFalse(evidence['training_started'])
        with self.assertRaisesRegex(ValueError,"Target is label-only.*site_eui"):self.audit(candidate,profile)
        self.assertEqual(candidate,original)
        for p in files:self.assertEqual(p.read_bytes(),before[str(p)])
    def test_existing_qualifier_guards_and_execution_modules_are_unchanged(self):
        self.assertEqual(A.REQUIRED_CHECKS,OLD.REQUIRED_CHECKS);self.assertEqual(len(A.REQUIRED_CHECKS),19)
        def functions(path):return {n.name:ast.dump(n,include_attributes=False) for n in ast.parse(path.read_text()).body if isinstance(n,ast.FunctionDef)}
        a,b=functions(ROOT/'scripts/audit_v41_rev18_tools.py'),functions(ROOT/'scripts/audit_v41_rev19_tools.py')
        changed=[name for name in a if a[name]!=b[name] and name!='_base']
        self.assertEqual(changed,['typed_feature_response_contract_audit'])
        with zipfile.ZipFile(OLD.ARCHIVE_PATH) as old,zipfile.ZipFile(A.ARCHIVE_PATH) as new:
            self.assertEqual(set(old.namelist()),set(new.namelist()))
            self.assertEqual({n for n in old.namelist() if old.read(n)!=new.read(n)}, {'frankenml_llm.py','frankenml_candidates.py','frankenml_supervised_features.py'})
            for name in ('frankenml_engine.py','frankenml_worker.py','frankenml_preflight.py','frankenml_models.py','frankenml_features.py','frankenml_research.py','frankenml_validation.py','frankenml_confirmation.py','frankenml_sequential_validation.py','frankenml_parent_contract.py'):
                self.assertEqual(old.read(name),new.read(name),name)

if __name__=='__main__':unittest.main(verbosity=2)
