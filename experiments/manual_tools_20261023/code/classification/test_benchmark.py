import copy
from types import SimpleNamespace
import tempfile
import unittest
from pathlib import Path
import numpy as np
import pandas as pd
import benchmark as b


class Contracts(unittest.TestCase):
    def test_group_split_no_overlap_and_complete(self):
        # Every feature pattern occurs twice; labels can conflict without
        # leaking the pair to a different partition.
        X=pd.DataFrame({'x':np.repeat(np.arange(600),2),'cat':np.repeat(np.arange(600)%3,2).astype(str)})
        y=np.repeat(np.arange(600)%3,2);y[::37]=(y[::37]+1)%3
        indices,g=b.partitions(X,y,19)
        self.assertEqual(sum(map(len,indices.values())),len(y))
        for name,left in indices.items():
            self.assertEqual(len(np.unique(y[left])),3)
            for other,right in indices.items():
                if name!=other:self.assertFalse(set(g[left])&set(g[right]))
        again,_=b.partitions(X,y,19)
        for key in indices:np.testing.assert_array_equal(indices[key],again[key])

    def test_group_weights_preserve_per_class_total(self):
        X=pd.DataFrame({'x':[0,0,0,1,2,2,3,4]});y=np.array([0,0,1,0,1,1,0,1])
        ordinary=b.weights(X,y,2,False);group=b.weights(X,y,2,True)
        for c in [0,1]:self.assertAlmostEqual(ordinary[y==c].sum(),group[y==c].sum())
        self.assertTrue((group>0).all());self.assertFalse(np.allclose(ordinary,group))

    def test_categorical_encoding_only_train_levels(self):
        train=pd.DataFrame({'cat':['x','y'],'v':[1.,np.nan]})
        valid=pd.DataFrame({'cat':['hidden'],'v':[100.]});query=valid.copy()
        a,v,q,cat=b.tree_frames(train,valid,query,'lightgbm')
        self.assertEqual(list(a['cat'].cat.categories),['x','y'])
        self.assertTrue(v['cat'].isna().all());self.assertEqual(a['v'][1],1.)
        self.assertEqual(cat,['cat']);self.assertTrue(train['v'].isna()[1])

    def test_nonstring_category_values_preserve_known_levels(self):
        train=pd.DataFrame({'cat':pd.Series([1,2,None],dtype='category')})
        valid=pd.DataFrame({'cat':pd.Series([1,3,None],dtype='object')})
        a,v,q,_=b.tree_frames(train,valid,valid,'lightgbm')
        self.assertEqual(a['cat'].cat.codes.tolist(),[0,1,-1])
        self.assertEqual(v['cat'].cat.codes.tolist(),[0,-1,-1])
        a,v,q,_=b.tree_frames(train,valid,valid,'catboost')
        self.assertEqual(a['cat'].tolist(),['1','2','__MISSING__'])

    def test_metrics_macro_confusion_probability(self):
        y=np.array([0,1,2]);p=np.eye(3)
        result=b.metrics(y,p,['a','b','c'])
        self.assertEqual(result['macro_f1'],1.);self.assertEqual(result['multiclass_brier'],0.)
        self.assertEqual(result['confusion'],np.eye(3,dtype=int).tolist())
        self.assertEqual(result['ece_15_equal_width'],0.)

    def test_temperature_preserves_hard_labels(self):
        p=np.array([[.2,.5,.3],[.9,.05,.05]])
        for t in [.25,1.,4.]:np.testing.assert_array_equal(b.temperature(p,t).argmax(1),p.argmax(1))

    def test_invalid_probability_rejected(self):
        for p in [[[np.nan,1]],[[0,0]],[[-1,2]]]:
            with self.assertRaises(ValueError):b.probabilities(p,1,2)

    def test_lgb_timeout_preserves_best_complete_iteration(self):
        from lightgbm.callback import CallbackEnv, EarlyStopException, early_stopping
        early = early_stopping(100, first_metric_only=True, verbose=False)
        now = [0.]
        stop = b.lgb_deadline_callback(early, 10., clock=lambda:now[0])
        for iteration, score in enumerate([.3, .7, .4]):
            env = CallbackEnv(model=None, params={}, iteration=iteration,
                begin_iteration=0, end_iteration=100,
                evaluation_result_list=[('valid_0','macro_f1',score,True)])
            early(env)
            if iteration == 2:
                now[0] = 11.
                with self.assertRaises(EarlyStopException) as caught: stop(env)
                self.assertEqual(caught.exception.best_iteration, 1)
                self.assertEqual(caught.exception.best_score[0][2], .7)
            else: stop(env)
        self.assertGreater(stop.order, early.order)

    def test_runtime_inventory_checks_bytes_and_extra_files(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder)/'runtime';root.mkdir();source=root/'a.py';source.write_text('one')
            inventory=Path(folder)/'inventory.json'
            b.save(inventory,{'root':str(root),'files':{'a.py':{'size':3,'sha256':b.sha(source)}}})
            self.assertEqual(b.verify_runtime(inventory),str(root))
            source.write_text('two')
            with self.assertRaises(ValueError):b.verify_runtime(inventory)
            source.write_text('one');(root/'extra.py').write_text('more')
            with self.assertRaises(ValueError):b.verify_runtime(inventory)

    def test_write_is_immutable(self):
        with tempfile.TemporaryDirectory() as folder:
            p=Path(folder)/'a.json';b.save(p,{'a':1})
            with self.assertRaises(FileExistsError):b.save(p,{'a':2})


if __name__=='__main__':unittest.main()
