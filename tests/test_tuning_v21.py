"""Pure ask/tell contracts: no model fitting, data files or provider calls."""
import copy
from pathlib import Path
import sys
import unittest
from unittest.mock import patch
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
import frankenml_tuning as tuning
from frankenml_candidates import effective_config, semantic_fingerprint


def parent(family='linear', task='classification', **changes):
    candidate={'family':family,'params':{'C':1.} if family=='linear' and task=='classification' else {},
               'features':{},'origin':'builtin'}
    candidate.update(changes)
    return {'trial_id':'parent_01','status':'ok','utility':.6,'split_hash':'primary_split',
            'purpose':'primary_search','candidate':candidate}


def measured(candidate, *, utility=.7, status='ok', split_hash='primary_split', trial_id='trial_02'):
    return {'trial_id':trial_id,'status':status,'utility':utility,'purpose':'primary_search',
            'split_hash':split_hash,'candidate':copy.deepcopy(candidate)}


class ParameterTunerTests(unittest.TestCase):
    def setUp(self):
        import optuna
        optuna.logging.set_verbosity(optuna.logging.ERROR)

    def test_lazy_backend_and_missing_dependency_fallback(self):
        with patch.object(tuning.importlib,'import_module',side_effect=ModuleNotFoundError('missing')) as load:
            optimizer=tuning.ParameterTuner(7,'classification','macro_f1',{})
            load.assert_not_called()
            self.assertIsNone(optimizer.propose(parent(),[],lambda c:False))
            self.assertEqual(optimizer.diagnostics()['last_status']['reason'],'optuna_backend_unavailable')
            self.assertIsNone(optimizer.propose(parent(),[],lambda c:False));self.assertEqual(load.call_count,1)

    def test_proposals_deterministic_and_locked_recipe_parent_immutable(self):
        source=parent('linear_svm',params={'C':1.,'max_iter':300,'loss':'hinge'},
            features={'drop_columns':['private'],'domain_weighting':'conditional'},
            cleaning={'method':'mad','action':'downweight'},class_weight_power=.5,
            feature_code='def build_features(train, valid, test):\n    return train, valid, test\n',
            evidence_audit={'call':99},target_transform='none')
        before=copy.deepcopy(source)
        a=tuning.ParameterTuner(7,'classification','macro_f1',{})
        b=tuning.ParameterTuner(7,'classification','macro_f1',{})
        ca=a.propose(source,[],lambda c:False);cb=b.propose(source,[],lambda c:False)
        self.assertEqual(ca,cb);self.assertEqual(source,before)
        self.assertEqual(ca['origin'],'builtin');self.assertEqual(ca['proposal_source'],'optuna')
        self.assertNotIn('evidence_audit',ca)
        self.assertEqual(ca['parent_id'],source['trial_id'])
        for key in ('features','cleaning','feature_code','class_weight_power','target_transform'):
            self.assertEqual(ca[key],source['candidate'][key])
        self.assertEqual(ca['params']['max_iter'],300);self.assertEqual(ca['params']['loss'],'hinge')
        self.assertEqual(a.observe(measured(ca))['optimizer_state'],'complete')
        self.assertEqual(b.observe(measured(cb))['optimizer_state'],'complete')
        self.assertEqual(a.propose(source,[],lambda c:False),b.propose(source,[],lambda c:False))

    def test_materialized_feature_request_is_a_locked_successful_parent(self):
        code='def build_features(train, valid, test):\n    return train, valid, test\n'
        source=parent(feature_request={'description':'already_materialized'},feature_code=code)
        without_request=copy.deepcopy(source);without_request['candidate'].pop('feature_request')
        optimizer=tuning.ParameterTuner(7,'classification','macro_f1',{})
        self.assertEqual(optimizer._identity(source['candidate'],source['split_hash'])[0],
                         optimizer._identity(without_request['candidate'],source['split_hash'])[0])
        candidate=optimizer.propose(source,[source],lambda c:False)
        self.assertIsNotNone(candidate);self.assertEqual(candidate['feature_code'],code)
        self.assertEqual(candidate['feature_request'],source['candidate']['feature_request'])
        self.assertEqual(optimizer.warm_started,1)
        # This is the engine's coder-admission predicate: materialized source
        # must not trigger another code request after parameter-only mutation.
        self.assertFalse(candidate.get('feature_request') and not candidate.get('feature_code'))
        self.assertEqual(optimizer.observe(measured(candidate))['optimizer_state'],'complete')
        for missing_code in (None,'','   ',False):
            unresolved=parent(feature_request={'description':'not_materialized'},feature_code=missing_code)
            self.assertIsNone(optimizer.propose(unresolved,[],lambda c:False))

    def test_supported_families_emit_valid_effective_params_without_nested_fit(self):
        for task in ('classification','regression','ranking'):
            families=(['lightgbm_ranker','catboost_ranker'] if task=='ranking' else
                ['catboost','lightgbm','xgboost','extra_trees','histgb','linear','text_linear','linear_svm','knn']
                +(['gaussian_nb'] if task=='classification' else []))
            for family in families:
                with self.subTest(task=task,family=family):
                    metric='rmse' if task=='regression' else 'ndcg_at_10' if task=='ranking' else 'macro_f1'
                    optimizer=tuning.ParameterTuner(7,task,metric,{})
                    candidate=optimizer.propose(parent(family,task),[],lambda c:False)
                    self.assertIsNotNone(candidate)
                    effective=effective_config(candidate,task_type=task,metric=metric,task_metadata={})
                    self.assertEqual(effective['family'],family)
                    self.assertEqual(optimizer.diagnostics()['model_fits_performed_by_tuner'],0)
                    self.assertEqual(optimizer.observe(measured(candidate))['optimizer_state'],'complete')

    def test_exact_pending_association_and_once_only_observation(self):
        optimizer=tuning.ParameterTuner(7,'classification','macro_f1',{})
        candidate=optimizer.propose(parent(),[],lambda c:False)
        changed=measured(candidate);changed['candidate']['params']['C']*=2
        self.assertEqual(optimizer.observe(changed)['status'],'ignored')
        wrong_split=measured(candidate,split_hash='secondary_split')
        self.assertEqual(optimizer.observe(wrong_split)['status'],'ignored')
        for purpose in ('secondary_validation','full_refit'):
            r=measured(candidate);r['purpose']=purpose
            self.assertEqual(optimizer.observe(r)['status'],'ignored')
        forged=measured(candidate);forged['candidate']['parameter_tuning']['association_id']='fake'
        self.assertEqual(optimizer.observe(forged)['status'],'ignored')
        wrong_parent=measured(candidate);wrong_parent['candidate']['parent_id']='another_parent'
        self.assertEqual(optimizer.observe(wrong_parent)['status'],'ignored')
        record=measured(candidate);record['candidate'].pop('parameter_tuning')
        self.assertEqual(optimizer.observe(record)['optimizer_state'],'complete')
        self.assertEqual(optimizer.observe(record)['status'],'ignored')
        self.assertEqual(optimizer.diagnostics()['observed'],1)
        self.assertEqual(optimizer.last_status['status'],'observed')
        self.assertEqual(optimizer.last_status['reason'],'successful_inner_utility')

    def test_failed_and_nonfinite_observations_tell_fail_not_fake_utility(self):
        optimizer=tuning.ParameterTuner(7,'classification','macro_f1',{})
        for status,utility in [('failed',.99),('ok',float('nan')),('ok',True),('ok',None)]:
            candidate=optimizer.propose(parent(),[],lambda c:False)
            receipt=optimizer.observe(measured(candidate,status=status,utility=utility))
            self.assertEqual(receipt['optimizer_state'],'fail')
            state=optimizer._studies[receipt['study_key']]['study'].trials[-1]
            self.assertEqual(state.state.name,'FAIL');self.assertIsNone(state.value)
        self.assertEqual(optimizer.diagnostics()['failed_or_discarded'],4)
        self.assertEqual(optimizer.last_status['optimizer_state'],'fail')

    def test_context_and_untuned_parameters_are_separate_studies(self):
        optimizer=tuning.ParameterTuner(7,'classification','macro_f1',{})
        sources=[parent(),parent(features={'missing_count':True}),parent(cleaning={'method':'iqr'}),
            parent(class_weight_power=.5),parent(params={'C':1.,'max_iter':500}),
            parent(feature_code='def transform(X):\n    return X\n')]
        changed_split=parent();changed_split['split_hash']='different_split';sources.append(changed_split)
        keys=[]
        for source in sources:
            c=optimizer.propose(source,[],lambda c:False);keys.append(c['parameter_tuning']['study_key'])
        self.assertEqual(len(set(keys)),len(sources))
        again=parent(params={'C':5.})
        c=optimizer.propose(again,[],lambda c:False)
        self.assertEqual(c['parameter_tuning']['study_key'],keys[0])
        self.assertEqual(optimizer.diagnostics()['study_count'],len(sources))

    def test_duplicate_asks_bounded_and_no_objective_invented(self):
        optimizer=tuning.ParameterTuner(7,'classification','macro_f1',{})
        self.assertIsNone(optimizer.propose(parent(),[],lambda c:True))
        self.assertEqual(optimizer.diagnostics()['asked'],8)
        self.assertEqual(optimizer.diagnostics()['duplicate_or_invalid_asks'],8)
        self.assertTrue(all(t.state.name=='FAIL' for s in optimizer._studies.values() for t in s['study'].trials))
        with patch.object(tuning,'MAX_TOTAL_ASKS',10):
            self.assertIsNone(optimizer.propose(parent(),[],lambda c:True))
            self.assertEqual(optimizer.asked,10)
            self.assertIsNone(optimizer.propose(parent(),[],lambda c:False));self.assertEqual(optimizer.asked,10)
            self.assertEqual(optimizer.last_status['reason'],'total_ask_cap')

    def test_warm_starts_only_same_context_complete_raw_valid_parameters(self):
        optimizer=tuning.ParameterTuner(7,'classification','macro_f1',{})
        source=parent();valid=copy.deepcopy(source);valid['trial_id']='warm_valid'
        missing=parent(params={});missing['trial_id']='missing'
        bad=parent(params={'C':1e6});bad['trial_id']='out_of_bounds'
        other=parent(features={'missing_count':True});other['trial_id']='other_representation'
        secondary=parent();secondary.update(trial_id='secondary',purpose='secondary_validation')
        history=[valid,missing,bad,other,secondary]
        c=optimizer.propose(source,history,lambda c:False)
        self.assertEqual(optimizer.warm_started,1)
        specs=copy.deepcopy(optimizer._studies[c['parameter_tuning']['study_key']]['specs'])
        record=measured(c);self.assertEqual(optimizer.observe(record)['status'],'observed')
        optimizer.propose(source,history+[record],lambda c:False)
        self.assertEqual(optimizer.warm_started,1)
        self.assertEqual(optimizer._studies[c['parameter_tuning']['study_key']]['specs'],specs)

    def test_count_fraction_union_warm_start_preserves_type(self):
        optimizer=tuning.ParameterTuner(7,'regression','rmse',{})
        count=parent('extra_trees','regression',params={'min_samples_leaf':1,'max_features':1})
        fraction=parent('extra_trees','regression',params={'min_samples_leaf':1,'max_features':1.})
        count['trial_id']='count';fraction['trial_id']='fraction'
        c=optimizer.propose(fraction,[count,fraction],lambda c:False)
        # float distribution requires fraction semantics; count-valued max_features
        # must not teach the optimizer that using one feature means all features.
        self.assertEqual(optimizer.warm_started,1)
        self.assertIsInstance(c['params']['max_features'],float)

    def test_unsupported_parent_and_no_success_fail_closed(self):
        for task,family in [('clustering','kmeans'),('regression','gaussian_nb'),('classification','ecod')]:
            optimizer=tuning.ParameterTuner(7,task,'macro_f1',{})
            self.assertIsNone(optimizer.propose(parent(family,task),[],lambda c:False))
            self.assertEqual(optimizer.asked,0)
        optimizer=tuning.ParameterTuner(7,'classification','macro_f1',{})
        for changes in ({'status':'failed'},{'utility':float('inf')},{'split_hash':None},{'purpose':'full_refit'}):
            p=parent();p.update(changes)
            self.assertIsNone(optimizer.propose(p,[],lambda c:False))
        p=parent(feature_request={'description':'not_materialized'})
        self.assertIsNone(optimizer.propose(p,[],lambda c:False))

    def test_startup_random_vs_tpe_is_explicit_per_locked_study(self):
        optimizer=tuning.ParameterTuner(7,'classification','macro_f1',{})
        c=optimizer.propose(parent(),[],lambda c:False)
        self.assertEqual(c['parameter_tuning']['sampling_phase'],'startup_random')
        optimizer.discard(c,split_hash='primary_split')
        history=[]
        for i in range(8):
            p=parent(params={'C':.1+i});p['trial_id']=f'warm_{i}';p['utility']=.5+.01*i
            history.append(p)
        c=optimizer.propose(parent(),history,lambda c:False)
        self.assertEqual(c['parameter_tuning']['sampling_phase'],'tpe')
        self.assertEqual(c['parameter_tuning']['completed_observations_before_ask'],8)
        self.assertEqual(optimizer.diagnostics()['startup_random_trials_per_study'],8)
        separate=optimizer.propose(parent(features={'missing_count':True}),history,lambda c:False)
        self.assertEqual(separate['parameter_tuning']['sampling_phase'],'startup_random')

    def test_discard_unscheduled_proposal_is_explicit_and_does_not_fit(self):
        optimizer=tuning.ParameterTuner(7,'classification','macro_f1',{})
        c=optimizer.propose(parent(),[],lambda c:False)
        receipt=optimizer.discard(c,split_hash='primary_split',reason='worker_budget_insufficient')
        self.assertEqual(receipt['optimizer_state'],'fail');self.assertFalse(receipt['model_fit_performed'])
        self.assertEqual(optimizer.diagnostics()['pending'],0)
        self.assertEqual(optimizer.last_status['status'],'discarded')
        self.assertEqual(optimizer.last_status['reason'],'worker_budget_insufficient')


if __name__=='__main__':unittest.main()
