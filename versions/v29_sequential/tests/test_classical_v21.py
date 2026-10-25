"""Tiny conventional-model contracts; no external data or remote services."""
import copy
import pickle
from pathlib import Path
import sys
import time
import unittest
from unittest.mock import patch
import numpy as np
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from frankenml_models import fit_predict, predict_bundle, _clean_parameters
from frankenml_classical import (ClassicalClassifier, ClassicalPreprocessor, WeightedKNN,
    fit_classical, normalize_classical_params, _check_matrix)


def data():
    rng=np.random.default_rng(19)
    local=np.tile(np.arange(3),12)
    X=pd.DataFrame({'signal':local+rng.normal(0,.25,len(local)),
                    'other':rng.normal(size=len(local)),
                    'category':np.array(['red','blue','green'])[local]})
    X.loc[0,'other']=np.nan
    return X,local


def fit(family, task='classification', strategy='native', **extra):
    X,y=data();y=np.array([0,2,4])[y] if task=='classification' else y.astype(float)+.1*X['other'].fillna(0).to_numpy()
    valid=X.iloc[:5].copy();valid.loc[:,'category']='unseen'
    params={'multiclass_strategy':strategy} if family in {'gaussian_nb','linear_svm'} else {'n_neighbors':5}
    if family=='linear_svm':params.update(max_iter=2000,tol=1e-4)
    return fit_predict(X,y,valid,valid.copy(),task_type=task,metric='macro_f1' if task=='classification' else 'rmse',
        n_classes=6 if task=='classification' else 0,candidate={'family':family,'params':params,'features':{},**extra},
        seed=7,threads=1,max_seconds=20,y_valid=y[:5]),X,y,valid


class ClassicalModelTests(unittest.TestCase):
    def test_non_supervised_cleaning_cannot_be_silently_ignored(self):
        X=pd.DataFrame({'x':[0.,1.]})
        for task in ('ranking','clustering','anomaly_detection'):
            with self.subTest(task=task), self.assertRaisesRegex(ValueError,'supervised'):
                fit_predict(X,np.array([0,1]),X,X,task_type=task,metric='rmse',n_classes=0,
                    candidate={'family':'kmeans','cleaning':{'method':'iqr'}},seed=7,threads=1,max_seconds=2)

    def test_all_classification_strategies_align_missing_global_classes_and_pickle(self):
        for family in ('gaussian_nb','linear_svm','knn'):
            for strategy in ('native','ovr','ovo') if family!='knn' else ('native',):
                with self.subTest(family=family,strategy=strategy):
                    result,_,_,valid=fit(family,strategy=strategy)
                    pred=result['test_pred']
                    self.assertEqual(pred.shape,(5,6));self.assertTrue(np.isfinite(pred).all())
                    np.testing.assert_allclose(pred.sum(axis=1),1.)
                    self.assertTrue((pred[:,[1,3,5]]<1e-8).all())
                    restored=pickle.loads(pickle.dumps(result['model']))
                    np.testing.assert_allclose(predict_bundle(restored,valid),pred)
                    m=result['metadata']['classical']
                    self.assertFalse(m['calibration_fitted'])
                    if family=='linear_svm':self.assertIn('uncalibrated',m['classification_scores'])
                    self.assertEqual(m['base_model_fits'],3 if strategy in ('ovr','ovo') else 1)

    def test_regression_and_full_refit_contract(self):
        for family in ('linear_svm','knn'):
            with self.subTest(family=family):
                result,X,y,valid=fit(family,task='regression')
                self.assertEqual(result['test_pred'].shape,(5,));self.assertTrue(np.isfinite(result['test_pred']).all())
                full=fit_predict(X,y,None,valid,task_type='regression',metric='rmse',n_classes=0,
                    candidate={'family':family,'params':{},'features':{}},seed=7,threads=1,max_seconds=20)
                self.assertIsNone(full['valid_pred'])
                self.assertEqual(full['metadata']['training_effective_rows'],len(X))
                np.testing.assert_allclose(predict_bundle(pickle.loads(pickle.dumps(full['model'])),valid),full['test_pred'])
        with self.assertRaisesRegex(ValueError,'classifier'):
            fit('gaussian_nb',task='regression')

    def test_train_only_imputation_onehot_scaling(self):
        X=pd.DataFrame({'x':[1.,np.nan,3.],'cat':['a','b','a']})
        before=X.copy(deep=True)
        p=ClassicalPreprocessor(['cat'],{'onehot_min_frequency':1})
        train=p.fit_transform(X)
        numeric=p.transformer_.named_transformers_['numeric']
        self.assertEqual(numeric.named_steps['impute'].statistics_[0],2.)
        self.assertEqual(numeric.named_steps['scale'].mean_[0],2.)
        categories=copy.deepcopy(p.transformer_.named_transformers_['categorical'].categories_)
        transformed=p.transform(pd.DataFrame({'x':[1000.,np.nan],'cat':['unknown','a']}))
        self.assertEqual(train.shape[1],transformed.shape[1])
        np.testing.assert_array_equal(categories[0],p.transformer_.named_transformers_['categorical'].categories_[0])
        self.assertTrue(np.isfinite(transformed.data if hasattr(transformed,'toarray') else transformed).all())
        pd.testing.assert_frame_equal(X,before)

    def test_weighted_knn_votes_means_zero_distances_and_zero_weight_exclusion(self):
        X=np.array([[0.],[2.]])
        params={'n_neighbors':2,'weights':'uniform','p':2}
        classifier=WeightedKNN('classification',params,1).fit(X,[0,1],[1.,9.])
        np.testing.assert_allclose(classifier.predict_proba(np.array([[1.]])),[[.1,.9]])
        regressor=WeightedKNN('regression',params,1).fit(X,[0.,10.],[1.,9.])
        np.testing.assert_allclose(regressor.predict(np.array([[1.]])),[9.])
        exact=WeightedKNN('regression',{**params,'weights':'distance'},1).fit(X,[0.,10.],[1.,9.])
        np.testing.assert_allclose(exact.predict(np.array([[0.]])),[0.])
        zero=WeightedKNN('regression',params,1).fit(X,[0.,10.],[0.,1.])
        self.assertEqual(zero.zero_weight_rows_excluded_,1)
        np.testing.assert_allclose(zero.predict(np.array([[0.]])),[10.])
        with self.assertRaises(ValueError):WeightedKNN('classification',params,1).fit(X,[0,1],[0.,1.])

    def test_gaussian_ovo_constant_pair_uses_explicit_weighted_prior(self):
        X=np.array([[0.],[0.],[0.],[0.],[10.],[10.]])
        y=np.array([0,0,1,1,2,2]);weights=np.array([1.,1.,3.,3.,1.,1.])
        params,_=normalize_classical_params('gaussian_nb',{'multiclass_strategy':'ovo'})
        model,_,meta=fit_classical(X,y,family='gaussian_nb',task_type='classification',params=params,
            weights=weights,seed=7,threads=1,deadline=time.monotonic()+10)
        prediction=model.predict_proba(np.array([[0.],[10.]]))
        self.assertTrue(np.isfinite(prediction).all());np.testing.assert_allclose(prediction.sum(axis=1),1.)
        self.assertEqual(meta['constant_prior_subproblems'],[0]);self.assertEqual(meta['base_model_fits'],2)
        np.testing.assert_allclose(model.estimators_[0].priors_,[.25,.75])
        self.assertGreater(prediction[1,2],prediction[1,0]);self.assertGreater(prediction[1,2],prediction[1,1])
        np.testing.assert_allclose(pickle.loads(pickle.dumps(model)).predict_proba(np.array([[10.]])),prediction[1:])

    def test_sample_weights_reach_every_ovo_binary_fit(self):
        X=np.arange(12,dtype=float).reshape(6,2);y=np.repeat(np.arange(3),2);w=np.arange(1,7,dtype=float)
        params,_=normalize_classical_params('gaussian_nb',{'multiclass_strategy':'ovo'})
        estimator=ClassicalClassifier('gaussian_nb',params,7).fit(X,y,w,deadline=time.monotonic()+10)
        for pair,model in zip(estimator.pairs_,estimator.estimators_):
            np.testing.assert_allclose(model.class_count_,[w[y==pair[0]].sum(),w[y==pair[1]].sum()])

    def test_caps_and_expired_deadline_fail_before_base_fit(self):
        params,_=normalize_classical_params('gaussian_nb',{'multiclass_strategy':'ovo'})
        with patch.object(ClassicalClassifier,'_new',side_effect=AssertionError('fit must not start')):
            with self.assertRaisesRegex(ValueError,'45'):
                ClassicalClassifier('gaussian_nb',params,1).fit(np.zeros((22,2)),np.repeat(np.arange(11),2),deadline=time.monotonic()+10)
            with self.assertRaisesRegex(ValueError,'32'):
                ClassicalClassifier('gaussian_nb',{**params,'multiclass_strategy':'native'},1).fit(np.zeros((66,2)),np.repeat(np.arange(33),2),deadline=time.monotonic()+10)
            with self.assertRaises(TimeoutError):
                ClassicalClassifier('gaussian_nb',params,1).fit(np.zeros((4,2)),[0,0,1,1],deadline=time.monotonic()-1)
        with self.assertRaisesRegex(ValueError,'4096'):_check_matrix(np.zeros((1,4097)))
        with patch('frankenml_classical.MAX_DENSE_CELLS',3):
            with self.assertRaisesRegex(ValueError,'dense'):
                ClassicalClassifier('gaussian_nb',params,1).fit(np.ones((4,2)),[0,0,1,1],deadline=time.monotonic()+10)

    def test_parameters_task_bounds_and_strategy(self):
        p,ignored=_clean_parameters('linear_svm',{'C':2.,'epsilon':.3,'loss':'squared_epsilon_insensitive','device':'gpu'},'regression')
        self.assertEqual(p['epsilon'],.3);self.assertIn('device',ignored)
        for bad in ({'multiclass_strategy':'all'}, {'tol':float('nan')},{'max_iter':True}):
            with self.subTest(bad=bad),self.assertRaises(ValueError):normalize_classical_params('linear_svm',bad)
        with self.assertRaises(ValueError):normalize_classical_params('linear_svm',{'multiclass_strategy':'ovo'},'regression')
        self.assertEqual(normalize_classical_params('gaussian_nb',{},None)[0]['multiclass_strategy'],'native')

    def test_training_cleaning_applies_before_feature_fit_and_keeps_validation_unchanged(self):
        X,y=data();X.loc[len(X)-1,'signal']=100000.
        valid=X.iloc[-2:].copy();before=X.copy(deep=True);seen=[]
        def cleaner(frame,target,config,**kwargs):
            seen.append((len(frame),len(target),set(kwargs)))
            return np.arange(len(frame)-1),np.ones(len(frame)-1),{'status':'applied','kept_rows':len(frame)-1}
        with patch('frankenml_cleaning.clean_training_rows',side_effect=cleaner):
            result=fit_predict(X,y,valid,valid.copy(),task_type='classification',metric='macro_f1',n_classes=3,
                candidate={'family':'knn','params':{},'features':{},'cleaning':{'method':'iqr'}},seed=7,threads=1,max_seconds=20)
        self.assertEqual(seen[0][:2],(len(X),len(X)))
        self.assertNotIn('X_valid',seen[0][2]);self.assertEqual(result['metadata']['training_input_rows'],len(X))
        self.assertEqual(result['metadata']['training_effective_rows'],len(X)-1)
        self.assertEqual(result['model'].preprocessor.training_rows_,len(X)-1)
        self.assertEqual(len(result['valid_pred']),len(valid));pd.testing.assert_frame_equal(X,before)

    def test_cleaning_receives_only_predictor_sources_retained_by_selectors(self):
        X,y=data();seen=[]
        def cleaner(frame,target,config,**kwargs):
            seen.append(kwargs['eligible_columns'])
            return np.arange(len(frame)),np.ones(len(frame)),{'status':'disabled'}
        with patch('frankenml_cleaning.clean_training_rows',side_effect=cleaner):
            fit_predict(X,y,X,X,task_type='classification',metric='macro_f1',n_classes=3,
                candidate={'family':'knn','params':{},'features':{'selected_columns':['signal','other'],
                    'drop_columns':['other']}},seed=7,threads=1,max_seconds=20)
        self.assertEqual(seen,[['signal']])

    def test_cleaning_weights_combine_with_class_weights_and_constant_regression(self):
        X=pd.DataFrame({'a':[-1.,1.,-1.,1.]});y=np.array([0,0,1,1])
        def cleaner(frame,target,config,**kwargs):return np.arange(len(frame)),np.array([1.,1.,.25,.25]),{'status':'applied'}
        with patch('frankenml_cleaning.clean_training_rows',side_effect=cleaner):
            result=fit_predict(X,y,X,X,task_type='classification',metric='macro_f1',n_classes=2,
                candidate={'family':'gaussian_nb','features':{},'params':{},'class_weight_power':1.},seed=7,threads=1,max_seconds=20)
        native=result['model'].estimator.estimators_[0]
        self.assertAlmostEqual(native.class_count_[0]/native.class_count_[1],4.)
        const=pd.DataFrame({'a':[1.,1.,1.,1.]})
        with patch('frankenml_cleaning.clean_training_rows',side_effect=cleaner):
            result=fit_predict(const,[0.,0.,10.,10.],const,const,task_type='regression',metric='rmse',n_classes=0,
                candidate={'family':'knn','features':{},'params':{}},seed=7,threads=1,max_seconds=20)
        np.testing.assert_allclose(result['test_pred'],2.)

if __name__=='__main__':unittest.main()
