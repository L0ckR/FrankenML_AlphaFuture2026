import copy
import importlib.util
import math
from pathlib import Path
import sys
import time
import unittest
from unittest.mock import patch

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT))
from tabm_adapter import TabMAdapter,TabMConfig,MixedPreprocessor,per_head_loss,mean_prediction,metric_value,_load_tabm
import numpy as np
import pandas as pd
import torch


class AdapterTests(unittest.TestCase):
    def config(self,**kwargs):
        return TabMConfig(k=2,d_block=8,n_blocks=1,batch_size=16,prediction_batch_size=7,
            max_epochs=3,patience=2,numeric_transform='standard',prediction_reserve_seconds=.1,**kwargs)

    def data(self):
        rng=np.random.default_rng(52)
        X=pd.DataFrame({'x':rng.normal(size=64),'z':rng.normal(size=64),'category':['a','b',None,'c']*16})
        X.loc[2,'x']=np.nan
        return X,np.where(X.z.to_numpy()>0,2,-3),7+2*X.z.to_numpy()

    def test_preprocessing_training_only_unknown_missing_and_schema(self):
        train=pd.DataFrame({'x':[1.,3.,np.nan,5.],'cat':['a','b',None,'a']})
        frozen=train.copy(deep=True)
        p=MixedPreprocessor(self.config()).fit(train)
        num,cat=p.transform(pd.DataFrame({'x':[999.,np.nan],'cat':['unseen',None]}))
        self.assertEqual(p.medians_.tolist(),[3.]);self.assertEqual(cat[:,0].tolist(),[0,1])
        self.assertTrue(np.isfinite(num).all());self.assertEqual(num[1,1],1.)
        pd.testing.assert_frame_equal(train,frozen)
        self.assertNotIn('str:unseen',p.vocabularies_['cat'])
        with self.assertRaises(ValueError):p.transform(train[['cat','x']])

    def test_bounded_categories_types_and_numeric_missing(self):
        frame=pd.DataFrame({'a':pd.Series([1,'1',None,'rare'],dtype=object),'bad':[np.nan,np.inf,-np.inf,np.nan]})
        p=MixedPreprocessor(TabMConfig(max_categories=3,numeric_transform='standard')).fit(frame)
        x,c=p.transform(frame)
        self.assertEqual(p.cardinalities_,[3]);self.assertTrue(np.isfinite(x).all())
        self.assertEqual(len(p.vocabularies_['a']),1)
        self.assertEqual(c[2,0],1);self.assertEqual(p.truncated_columns_,['a'])

    def test_optional_embedding_dependency_fails_explicitly(self):
        cls=_load_tabm()
        model=cls.make(n_num_features=2,d_out=1,k=2,d_block=8,n_blocks=1)
        self.assertEqual(tuple(model(torch.zeros(3,2)).shape),(3,2,1))
        with self.assertRaisesRegex(ImportError,'optional rtdl'):
            cls.make(n_num_features=2,d_out=1,num_embeddings=torch.nn.Identity())

    def test_per_head_loss_not_loss_of_mean(self):
        logits=torch.tensor([[[10.,0.],[0.,1.]],[[2.,0.],[0.,5.]]])
        y=torch.tensor([0,1]);w=torch.tensor([1.,3.])
        actual=per_head_loss(logits,y,'classification',w)
        manual=torch.stack([torch.nn.functional.cross_entropy(logits[:,i],y,reduction='none') for i in range(2)],1).mean(1)
        self.assertAlmostEqual(actual.item(),((manual*w).sum()/w.sum()).item(),places=6)
        probs=mean_prediction(logits,'classification')
        self.assertTrue(torch.allclose(probs,logits.softmax(-1).mean(1)))
        self.assertFalse(torch.allclose(probs,logits.mean(1).softmax(-1)))

    def test_regression_standardized_target_inverse_and_restored_threads(self):
        X,_,y=self.data();original=torch.get_num_threads()
        model=TabMAdapter('regression',seconds=20,threads=1,config=self.config()).fit(X.iloc[:48],y[:48],X.iloc[48:],y[48:])
        self.assertEqual(torch.get_num_threads(),original)
        prediction=model.predict(X.iloc[48:]);self.assertTrue(np.isfinite(prediction).all());self.assertEqual(prediction.shape,(16,))
        self.assertAlmostEqual(model.target_mean_,float(y[:48].mean()))
        self.assertGreater(model.best_epoch_,0)
        self.assertAlmostEqual(metric_value(y[48:],prediction,'rmse'),model.metadata_['best_validation_metric'],places=6)
        self.assertEqual(model.metadata_['device'],'cpu');self.assertFalse(model.metadata_['full_refit'])

    def test_class_probability_order_unknown_categories_and_weights(self):
        X,y,_=self.data();weights=np.linspace(.2,2,48)
        model=TabMAdapter('classification','log_loss',seconds=20,threads=1,config=self.config()).fit(
            X.iloc[:48],y[:48],X.iloc[48:],y[48:],classes=np.array([2,-3]),sample_weight=weights)
        new=X.iloc[48:].copy();new.loc[:,'category']='unknown';pred=model.predict(new)
        self.assertEqual(model.classes_.tolist(),[2,-3]);self.assertEqual(pred.shape,(16,2))
        np.testing.assert_allclose(pred.sum(1),1,atol=1e-6)
        self.assertTrue(model.metadata_['sample_weighted'])
        mapped=(y[48:]!=-3).astype(int) # actual desired mapping2->0,-3->1
        mapped=np.asarray([0 if v==2 else 1 for v in y[48:]])
        originalpred=model.predict(X.iloc[48:])
        self.assertAlmostEqual(metric_value(mapped,originalpred,'log_loss'),model.metadata_['best_validation_metric'],places=6)

    def test_deadline_refuses_untrained_and_no_late_prediction(self):
        X,y,_=self.data();model=TabMAdapter('classification',seconds=5,threads=1,config=self.config())
        with self.assertRaises(TimeoutError):model.fit(X,y,X,y,deadline=time.monotonic()-1)
        with self.assertRaises(RuntimeError):model.predict(X)
        model.fit(X.iloc[:48],y[:48],X.iloc[48:],y[48:])
        with self.assertRaises(TimeoutError):model.predict(X,deadline=time.monotonic()-1)

    def test_restores_best_completed_checkpoint_after_later_worse_metric(self):
        X,_,y=self.data();model=TabMAdapter('regression',seconds=20,threads=1,config=self.config())
        with patch('tabm_adapter.metric_value',side_effect=[.1,.2,.3]):
            model.fit(X.iloc[:48],y[:48],X.iloc[48:],y[48:])
        self.assertEqual(model.best_epoch_,1);self.assertEqual(model.metadata_['stop_reason'],'patience')
        self.assertEqual(model.metadata_['best_validation_metric'],.1)
        self.assertEqual([h['selected'] for h in model.metadata_['history']],[True,False,False])

    def test_config_and_declared_class_fail_closed(self):
        with self.assertRaises(ValueError):TabMAdapter('classification',threads=9)
        with self.assertRaises(ValueError):TabMConfig(prediction_reserve_fraction=.8)
        X,y,_=self.data()
        with self.assertRaisesRegex(ValueError,'Every declared class'):
            TabMAdapter('classification',threads=1,config=self.config()).fit(X,y,X,y,classes=[-3,2,99])

class FixedRefitTests(unittest.TestCase):
    config=AdapterTests.config
    data=AdapterTests.data
    def test_fixed_refit_uses_no_validation_or_metric(self):
        X,_,y=self.data();model=TabMAdapter('regression',seconds=20,threads=1,config=self.config())
        with patch('tabm_adapter.metric_value',side_effect=AssertionError('Refit must not score validation')):
            model.fit_fixed(X,y,epochs=2)
        self.assertTrue(model.metadata_['full_refit']);self.assertFalse(model.metadata_['validation_labels_used'])
        self.assertEqual(model.metadata_['valid_rows'],0);self.assertEqual(model.best_epoch_,2)
        self.assertIsNone(model.metadata_['best_validation_metric'])
        self.assertEqual(model.metadata_['stop_reason'],'fixed_epochs_completed')
        self.assertTrue(np.isfinite(model.predict(X.iloc[:3])).all())

    def test_fixed_refit_rejects_validation_and_incomplete_fit(self):
        X,_,y=self.data();model=TabMAdapter('regression',seconds=20,threads=1,config=self.config())
        with self.assertRaises(ValueError):model.fit(X,y,X,y,fixed_epochs=2)
        with self.assertRaises(TimeoutError):model.fit_fixed(X,y,epochs=2,deadline=time.monotonic()-1)
        with self.assertRaises(RuntimeError):model.predict(X)
        with self.assertRaises(ValueError):model.fit_fixed(X,y,epochs=5)

    def test_mid_refit_timeout_never_publishes_partial_checkpoint(self):
        X,_,y=self.data();model=TabMAdapter('regression',seconds=20,threads=1,config=self.config())
        calls=[]
        def interrupted(*args,**kwargs):
            calls.append(1)
            if len(calls)>4:raise TimeoutError('Simulated deadline after one completed epoch')
            return per_head_loss(*args,**kwargs)
        with patch('tabm_adapter.per_head_loss',side_effect=interrupted):
            with self.assertRaisesRegex(TimeoutError,'refit incomplete'):
                model.fit_fixed(X,y,epochs=2)
        self.assertEqual(len(calls),5)
        with self.assertRaises(RuntimeError):model.predict(X)

    def test_nonfinite_deadline_and_unsupported_metric_rejected(self):
        X,y,_=self.data();model=TabMAdapter('classification',threads=1,config=self.config())
        with self.assertRaises(ValueError):model.fit(X,y,X,y,deadline=math.nan)
        with self.assertRaises(ValueError):TabMAdapter('regression','macro_f1')

if __name__=='__main__':unittest.main()
