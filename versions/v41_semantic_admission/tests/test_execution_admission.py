"""Admission is exact feasibility, never a replacement quality guard."""
import copy
import os
from pathlib import Path
import sys
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import numpy as np
import pandas as pd
SRC=Path(os.environ.get('V41_SOURCE_DIR',Path(__file__).resolve().parents[1]/'src'))
sys.path.insert(0,str(SRC))
from frankenml_preflight import AdmissionRejected, exact_oof_admission, worker_admission


def candidate(method='stack'):
    spec={'method':method,'members':[
        {'trial_id':'a','recipe':{'family':'lightgbm','params':{'n_estimators':10},'features':{}}},
        {'trial_id':'b','recipe':{'family':'xgboost','params':{'n_estimators':10},'features':{}}}]}
    if method=='stack': spec.update(folds=3,meta={'kind':'ridge','alpha':1.})
    else: spec['weights']=[.5,.5]
    return {'family':'llm_ensemble','ensemble':spec,'features':{},'params':{}}


def frame(periods=3):
    n=periods*30
    return pd.DataFrame({'period':np.repeat(np.arange(periods),30),'x':np.arange(n,dtype=float)}),np.arange(n,dtype=float)*.1


class AdmissionTests(unittest.TestCase):
    def test_oof_rejects_one_and_two_periods_without_model(self):
        for periods in (1,2):
            X,y=frame(periods)
            with patch('frankenml_models.fit_predict',side_effect=AssertionError('No learner fit')) as fit:
                with self.assertRaises(AdmissionRejected) as caught:
                    exact_oof_admission(candidate(),X,y,task_type='regression',seed=7,time_column='period')
                self.assertLess(caught.exception.evidence['created_folds'],2)
                fit.assert_not_called()

    def test_oof_admits_exact_valid_plan_and_fixedblend_skips(self):
        X,y=frame(3)
        row=exact_oof_admission(candidate(),X,y,task_type='regression',seed=7,time_column='period')
        self.assertEqual(row['created_folds'],2)
        X,y=frame(1)
        self.assertEqual(exact_oof_admission(candidate('blend'),X,y,task_type='regression',seed=7,time_column='period')['status'],'not_applicable')

    def test_malformed_oof_is_error_not_rejection(self):
        X,y=frame()
        with self.assertRaises(ValueError) as caught:
            exact_oof_admission(candidate(),X,y,task_type='regression',seed=7,time_column='missing')
        self.assertNotIsInstance(caught.exception,AdmissionRejected)

    def test_required_secondary_rejects_before_primary_worker(self):
        from frankenml_engine import Engine
        from frankenml_search import ExperimentGraph
        X,y=frame(3)
        engine=Engine.__new__(Engine)
        engine.task=SimpleNamespace(X=X,y=y,task_type='regression',groups=None)
        engine.config=SimpleNamespace(seed=7)
        engine.graph=ExperimentGraph('regression','rmse','portfolio',7,'adaptive')
        engine.split_info={'kind':'temporal','details':{'column':'period'}}
        engine.train_idx=np.arange(90)
        engine._secondary_plan=lambda: ([{'train_idx':np.arange(30)}],{})
        with patch('frankenml_engine.run_worker',side_effect=AssertionError('No worker')) as worker:
            with self.assertRaises(AdmissionRejected) as caught: engine._preflight_ensemble_oof(candidate())
            self.assertIn('required_secondary_0',str(caught.exception));worker.assert_not_called()
            with self.assertRaises(AdmissionRejected):engine._preflight_ensemble_oof(candidate())

    def test_gaussian_exact_onehot_width_without_estimator(self):
        # 40 raw category columns become160 encoded columns, not41.
        n=1000
        rng=np.random.RandomState(42)
        X=pd.DataFrame({f'c{i}':np.array(['a','b','c','d'])[rng.randint(0,4,n)] for i in range(40)})
        X['varying']=np.arange(n)
        req={'candidate':{'family':'gaussian_nb','features':{},'params':{}},'task_type':'classification','seed':7,'max_seconds':30}
        data={'X_train':X,'y_train':np.arange(n)%2,'X_test':X.iloc[:2]}
        with patch('frankenml_classical.MAX_DENSE_CELLS',100000),patch('sklearn.naive_bayes.GaussianNB.fit',side_effect=AssertionError('No fit')) as fit:
            with self.assertRaises(AdmissionRejected) as caught:worker_admission(req,data)
            row=caught.exception.evidence
            self.assertGreater(row['encoded_features'],len(X.columns))
            self.assertEqual(row['supervised_estimator_fits'],0);fit.assert_not_called()

    def test_constant_paths_not_rejected_by_irrelevant_dense_cap(self):
        req={'candidate':{'family':'gaussian_nb','features':{},'params':{}},'task_type':'classification','seed':7,'max_seconds':30}
        for X,y in ((pd.DataFrame({'x':np.arange(30)}),np.zeros(30)),
                    (pd.DataFrame({'x':np.zeros(30)}),np.arange(30)%2)):
            with patch('frankenml_classical.MAX_DENSE_CELLS',1):
                self.assertEqual(worker_admission(req,{'X_train':X,'y_train':y,'X_test':X})[0]['status'],'not_applicable')

    def test_prediction_size_checked_before_fit(self):
        req={'candidate':{'family':'gaussian_nb','features':{},'params':{}},'task_type':'classification','seed':7,'max_seconds':30}
        X=pd.DataFrame({'x':np.arange(30,dtype=float)})
        with patch('frankenml_classical.MAX_DENSE_CELLS',100):
            with self.assertRaises(AdmissionRejected) as caught:
                worker_admission(req,{'X_train':X,'y_train':np.arange(30)%2,'X_test':pd.concat([X]*10)})
            self.assertIn('X_test',str(caught.exception))

    def test_unexpected_preparation_exception_is_not_rejected(self):
        req={'candidate':{'family':'gaussian_nb','features':{},'params':{}},'task_type':'classification','seed':7,'max_seconds':30}
        X=pd.DataFrame({'x':np.arange(30,dtype=float)})
        with patch('frankenml_features.FeatureBuilder.fit_transform',side_effect=RuntimeError('unexpected')):
            with self.assertRaises(RuntimeError):worker_admission(req,{'X_train':X,'y_train':np.arange(30)%2,'X_test':X})

    def test_nontrivial_cleaning_not_fitted_twice(self):
        from frankenml_cleaning import normalize_cleaning_config
        config=normalize_cleaning_config({'method':'isolation_forest'})
        req={'candidate':{'family':'gaussian_nb','features':{},'params':{},'cleaning':config},'task_type':'classification','seed':7,'max_seconds':30}
        X=pd.DataFrame({'x':np.arange(30,dtype=float)})
        with patch('frankenml_cleaning.clean_training_rows',side_effect=AssertionError('No duplicate detector')) as clean:
            self.assertEqual(worker_admission(req,{'X_train':X,'y_train':np.arange(30)%2,'X_test':X})[0]['status'],'deferred')
            clean.assert_not_called()

if __name__=='__main__':unittest.main()
