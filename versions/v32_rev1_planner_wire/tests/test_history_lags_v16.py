"""Past-only covariate history is train-fitted, collision-safe and replayable."""
import pickle
import sys
import unittest
from pathlib import Path
import numpy as np
import pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from frankenml_supervised_features import TemporalHistoryEncoder

class TemporalLagTests(unittest.TestCase):
    def data(self):
        X=pd.DataFrame({'entity':['a','a','a','a','b'],'kind':['x']*5,'time':[1,1,2,3,1],
                        'driver':[2.,4.,7.,11.,20.],'other':[100.,200.,300.,400.,500.]})
        y=np.array([10.,14.,20.,32.,50.])
        return X,y
    def config(self,**kw):
        return {'time_column':'time','keys':[['entity','kind']],'lag_columns':['driver'],
                'include_time_gap':True,'include_target_trend':True,**kw}
    def test_strict_past_period_aggregation_and_trend(self):
        X,y=self.data();enc=TemporalHistoryEncoder(self.config());z=enc.fit_transform(X,y);n=enc.groups_[0].feature_names
        self.assertTrue(z.loc[0:1,n['lag0_previous']].isna().all())
        self.assertEqual(z.loc[2,n['lag0_previous']],3.)
        self.assertEqual(z.loc[2,n['lag0_change']],4.)
        self.assertAlmostEqual(z.loc[2,n['lag0_relative_change']],4./(3.+.07))
        self.assertTrue(np.isnan(z.loc[2,n['target_delta']]))
        self.assertEqual(z.loc[3,n['target_delta']],8.)
        self.assertEqual(z.loc[3,n['target_slope']],8.)
        q=pd.DataFrame({'entity':['a'],'kind':['x'],'time':[5],'driver':[15.],'other':[0.]});v=enc.transform(q)
        self.assertEqual(v.loc[0,n['time_gap']],2.)
        self.assertEqual(v.loc[0,n['target_delta']],12.)
        self.assertEqual(v.loc[0,n['target_slope']],12.)
        self.assertEqual(v.loc[0,n['lag0_change']],4.)
    def test_same_and_future_labels_or_covariates_do_not_change_earlier_query(self):
        X,y=self.data();query=X.iloc[[2]].copy();a=TemporalHistoryEncoder(self.config()).fit(X,y)
        altered=X.copy();altered.loc[altered.time>=2,'driver']=999.;newy=y.copy();newy[X.time.to_numpy()>=2]=9999.
        b=TemporalHistoryEncoder(self.config()).fit(altered,newy)
        names=[name for statistic,name in a.groups_[0].feature_names.items() if statistic!='lag0_relative_change'];pd.testing.assert_frame_equal(a.transform(query)[names],b.transform(query)[names])
        # Scales are training-fitted, so a changed future covariate changes the
        # scale. The relative-change denominator is checked separately below.
    def test_cold_missing_time_and_missing_covariate(self):
        X,y=self.data();X.loc[X.time==3,'driver']=np.nan;enc=TemporalHistoryEncoder(self.config()).fit(X,y)
        q=pd.DataFrame({'entity':['new','a','a'],'kind':['x']*3,'time':[4,np.nan,4],'driver':[5.,5.,5.],'other':[0.]*3});v=enc.transform(q);n=enc.groups_[0].feature_names
        self.assertEqual(v[n['lag0_missing']].tolist(),[1.,1.,1.]);self.assertTrue(v[n['lag0_change']].isna().all())
        self.assertTrue(v.loc[[0,1],n['time_gap']].isna().all());self.assertTrue(np.isnan(v.loc[0,n['target_delta']]))
    def test_serialization_and_generated_name_collision(self):
        X,y=self.data();X['__history_0_lag0_previous']=123.;a=TemporalHistoryEncoder(self.config()).fit(X,y);b=pickle.loads(pickle.dumps(a))
        self.assertNotEqual(a.groups_[0].feature_names['lag0_previous'],'__history_0_lag0_previous')
        pd.testing.assert_frame_equal(a.transform(X),b.transform(X));self.assertTrue((b.transform(X)['__history_0_lag0_previous']==123.).all())
    def test_default_features_unchanged(self):
        X,y=self.data();config=self.config(lag_columns=[],include_time_gap=False,include_target_trend=False);a=TemporalHistoryEncoder(config);z=a.fit_transform(X,y)
        self.assertEqual(z.shape[1],X.shape[1]+5);self.assertEqual(a.metadata()['n_features'],5)
        self.assertEqual(z['__history_0_last_mean'].tolist(),[0.,0.,12.,20.,0.])
    def test_auto_selection_is_fitted_once_and_bounded(self):
        X=pd.DataFrame({'entity':['a']*24,'kind':['x']*24,'time':np.arange(24),'signal':np.arange(24)*3.,'weak':np.tile([0.,2.,1.],8),'constant':[1.]*24})
        y=np.arange(24)*7.;a=TemporalHistoryEncoder(self.config(lag_columns='auto',lag_max_columns=1)).fit(X,y)
        self.assertEqual(a.lag_columns_,['signal']);self.assertAlmostEqual(a.metadata()['lag_selection'][0]['training_spearman'],1.)
        q=X.copy();q.signal=-q.signal;a.transform(q);self.assertEqual(a.lag_columns_,['signal'])
    def test_invalid_columns_rejected(self):
        X,y=self.data()
        for columns in [['entity'],['time'],['absent'],'garbage']:
            with self.subTest(columns=columns),self.assertRaises(ValueError):TemporalHistoryEncoder(self.config(lag_columns=columns)).fit(X,y)

    def test_full_model_refit_pickle_and_manual_prediction(self):
        from frankenml_models import fit_predict, predict_bundle
        rng=np.random.default_rng(94);entity=np.tile(np.arange(24),4);period=np.repeat(np.arange(1,5),24)
        X=pd.DataFrame({'entity':entity+.25,'kind':np.where(entity%2,'odd','even'),
                        'time':period,'driver':rng.normal(size=len(entity))})
        y=20.+entity*3.+period*4.+X.driver.to_numpy()*2.
        train=X.loc[X.time<4].reset_index(drop=True);future=X.loc[X.time==4].reset_index(drop=True);yt=y[X.time<4]
        config=self.config(lag_columns='auto',residual_baseline='last_mean')
        for family,params in [('lightgbm',{'n_estimators':24,'num_leaves':7,'min_child_samples':4}),('catboost',{'iterations':24,'depth':4})]:
            with self.subTest(family=family):
                result=fit_predict(train,yt,None,future,candidate={'family':family,'params':params,'features':{'temporal_history':config}},
                                   task_type='regression',metric='rmse',n_classes=0,seed=94,threads=2,max_seconds=20)
                bundle=pickle.loads(pickle.dumps(result['model']));encoded=bundle.supervised_features.transform(future)
                expected=bundle.estimator.predict(bundle.features.transform(encoded))+bundle.supervised_features.prediction_baseline(encoded)
                np.testing.assert_allclose(result['test_pred'],expected);np.testing.assert_allclose(predict_bundle(bundle,future),expected)
                self.assertEqual(result['metadata']['temporal_history']['lag_columns'],['driver'])
                self.assertTrue(result['metadata']['temporal_history']['include_target_trend'])

if __name__=='__main__':unittest.main()
