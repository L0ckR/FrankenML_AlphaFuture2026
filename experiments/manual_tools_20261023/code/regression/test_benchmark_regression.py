"""Tiny, model-free contract checks for the fixed manual pilot."""
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import zipfile
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('pilot', HERE/'benchmark_regression.py')
pilot = importlib.util.module_from_spec(spec); spec.loader.exec_module(pilot)

class PilotTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(); self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def frozen(self):
        archive = self.root/'source.zip'
        with zipfile.ZipFile(archive, 'w') as z: z.writestr('safe.py', 'SAFE=True\n')
        tabm = self.root/'tabm'; (tabm/'vendor').mkdir(parents=True)
        (tabm/'tabm_adapter.py').write_text('# fake module\n')
        (tabm/'vendor'/'LICENSE').write_text('test fixture')
        train = pd.DataFrame(dict(id=np.arange(24), Year_Factor=np.repeat([1,2,3,4],6),
                                  State_Factor=['001']*24, site_eui=np.arange(24,dtype=float)))
        train.to_csv(self.root/'train.csv', index=False)
        pd.DataFrame([['Year_Factor','feature','numeric'],['State_Factor','feature','category']],
                     columns=['feature','role','dtype']).to_csv(self.root/'dictionary.csv', index=False)
        (self.root/'task.md').write_text('Synthetic regression')
        python_link = self.root/'venv_python'; python_link.symlink_to(sys.executable)
        runtime=self.root/'runtime';runtime.mkdir();(runtime/'sentinel').write_text('runtime')
        inventory=self.root/'inventory.json'
        pilot.write(inventory,dict(root=str(runtime),files={'sentinel':dict(size=7,sha256=pilot.sha(runtime/'sentinel'))}))
        args = SimpleNamespace(output=str(self.root/'study'), archive=str(archive), archive_sha256=pilot.sha(archive),
              train_csv=str(self.root/'train.csv'), dictionary=str(self.root/'dictionary.csv'), task=str(self.root/'task.md'),
              tabm_dir=str(tabm), python=str(python_link), torch_runtime=str(self.root/'runtime'),
              tabm_runtime_inventory=str(inventory),
              seconds=600, threads=1, memory_mb=4096, seed=123)
        pilot.freeze(args)
        out = Path(args.output); return out, pilot.read(out/'plan.json')

    def test_freeze_four_periods_and_no_final_early_stop_labels(self):
        out, plan = self.frozen()
        self.assertEqual([w['fit_rows'] for w in plan['windows']], [6,12,18])
        self.assertEqual([w['valid_rows'] for w in plan['windows']], [6,6,6])
        self.assertFalse((out/'data/period_4/early_stop_labels.npy').exists())
        final = pd.read_csv(out/'data/period_4/train.csv')
        self.assertLess(final.Year_Factor.max(),4)
        self.assertNotIn('site_eui', pd.read_csv(out/'data/period_4/valid_features.csv'))
        self.assertNotIn('id', final)
        self.assertEqual(plan['maximum_primary_fits'], 9)
        self.assertEqual(plan['maximum_feature_imputer_fits'], 6)
        self.assertEqual(plan['runtime_python'], str(self.root/'venv_python'))
        self.assertNotEqual(plan['runtime_python'], str(Path(sys.executable).resolve()))
        lexical = pilot.load_frame(out/'data/period_4/valid_features.csv',plan['categories'])
        self.assertEqual(set(lexical.State_Factor), {'001'})

    def test_signature_change_fails_before_run(self):
        out, plan = self.frozen()
        (out/'data/period_2/train.csv').write_text('changed')
        with self.assertRaisesRegex(ValueError,'Frozen file mismatch'):
            pilot.verify(out,plan)

    def test_runtime_membership_and_content_are_sealed(self):
        out, plan = self.frozen()
        (self.root/'runtime'/'new.py').write_text('extra')
        with self.assertRaisesRegex(ValueError,'membership'):
            pilot.verify(out,plan)
        (self.root/'runtime'/'new.py').unlink()
        (self.root/'runtime'/'sentinel').write_text('changed')
        with self.assertRaisesRegex(ValueError,'content'):
            pilot.verify(out,plan)

    def test_resource_violation_never_passes_even_if_child_returns_zero(self):
        out, plan = self.frozen()
        class Process:
            pid=999999999
            def __init__(self, command, **kwargs):
                window=command[command.index('--window')+1];method=command[command.index('--method')+1]
                job=out/'runs'/window/method
                np.save(job/'prediction.npy',np.array([0.]))
                pilot.write(job/'result.json',dict(status='ok',prediction_sha256=pilot.sha(job/'prediction.npy')))
            def poll(self): return None
            def wait(self,timeout=None): return 0
        with patch.object(pilot.subprocess,'Popen',Process),patch.object(pilot,'rss_tree',return_value=10**13),patch.object(pilot.os,'killpg'):
            pilot.run(SimpleNamespace(output=str(out)))
        for w in plan['windows']:
            for m in plan['methods']:
                r=pilot.read(out/'runs'/w['id']/m/'receipt.json')
                self.assertEqual(r['status'],'failed')
                self.assertEqual(r['stop_reason'],'aggregate_rss_limit')

    def test_freeze_is_exclusive(self):
        out, _ = self.frozen()
        with self.assertRaises(FileExistsError): out.mkdir(exist_ok=False)

    def test_no_evaluation_before_all_terminal_attempts(self):
        out, _ = self.frozen()
        with patch('numpy.load', side_effect=AssertionError('labels opened')):
            with self.assertRaisesRegex(ValueError,'barrier'):
                pilot.summarize(SimpleNamespace(output=str(out)))
        pilot.write(out/'run_completed.json',dict(terminal_attempts=9))
        with patch('numpy.load', side_effect=AssertionError('labels opened')):
            with self.assertRaises(FileNotFoundError):
                pilot.summarize(SimpleNamespace(output=str(out)))
        self.assertFalse((out/'evaluation_started.json').exists())

    def test_x_only_imputer_preserves_original_and_excludes_supervised_features(self):
        calls=[]
        class Fake:
            def __init__(self,**kw): pass
            def fit(self,X,y):
                calls.append((list(X),y.copy()))
                self.mean=float(y.mean()); return self
            def predict(self,X): return np.full(len(X),self.mean)
        a=pd.DataFrame(dict(x=np.arange(150),energy_star_rating=np.r_[np.arange(140),[np.nan]*10],
                            year_built=np.r_[np.arange(1900,2040),[0]*10],cat=['a']*150,
                            __history_0_last_mean=np.arange(150)*9000))
        b=a.iloc[:4].copy(); b.loc[b.index[:2],'energy_star_rating']=np.nan
        p=dict(features=['x','energy_star_rating','year_built','cat'],categories=['cat'],imputation=pilot.IMPUTE,
               imputer={},threads=1,seed=123)
        with patch('lightgbm.LGBMRegressor',Fake):
            aa,bb,meta=pilot.learned_fill(a,b,p,float('inf'))
        pd.testing.assert_frame_equal(aa[list(a)],a)
        pd.testing.assert_frame_equal(bb[list(b)],b)
        self.assertEqual(len(calls),2)
        self.assertNotIn('energy_star_rating',calls[0][0])
        self.assertNotIn('__history_0_last_mean',calls[0][0])
        self.assertNotIn('site_eui',calls[0][0])
        self.assertEqual(meta[1]['fit_rows'],140)
        self.assertTrue(np.isfinite(aa['__learned_fill_year_built']).all())

    def test_final_worker_never_loads_confirmation_y_and_locks_rounds(self):
        out=self.root/'study'; data=out/'data/period_4'; data.mkdir(parents=True)
        a=pd.DataFrame(dict(x=[1.,2.,3.],site_eui=[2.,3.,4.]))
        a.to_csv(data/'train.csv',index=False); a[['x']].to_csv(data/'valid_features.csv',index=False)
        job=out/'runs/period_4/cat_history'; job.mkdir(parents=True)
        for period,best in [('period_2',7),('period_3',10)]:
            d=out/'runs'/period/'cat_history'; d.mkdir(parents=True)
            pilot.write(d/'result.json',dict(status='ok',best_rounds=best))
        p=dict(seconds=600,threads=1,seed=123,categories=[],catboost=pilot.CAT,history={},
               windows=[dict(id='period_2'),dict(id='period_3'),
                        dict(id='period_4',role='locked_confirmation',split_hash='split')])
        pilot.write(out/'plan.json',p)
        calls=[]
        class History:
            def __init__(self,c): pass
            def fit_transform(self,X,y): return self.transform(X)
            def transform(self,X):
                r=X.copy();r['__history_0_cold_start']=False;return r
            def prediction_baseline(self,X,mode): return np.zeros(len(X))
            def metadata(self): return dict(strictly_earlier_periods_only=True)
        class Builder:
            def __init__(self,*a,**k): self.categorical_indices_=[]
            def fit_transform(self,X):return X
            def transform(self,X):return X
        class Model:
            def __init__(self,**kw):self.tree_count_=kw['iterations'];calls.append(kw)
            def fit(self,X,y,**kw):self.kw=kw;calls.append(kw)
            def predict(self,X):return np.zeros(len(X))
        modules={'frankenml_supervised_features':SimpleNamespace(TemporalHistoryEncoder=History),
                 'frankenml_features':SimpleNamespace(FeatureBuilder=Builder),
                 'catboost':SimpleNamespace(CatBoostRegressor=Model)}
        with patch.dict(sys.modules,modules), patch('numpy.load',side_effect=AssertionError('sealed y accessed')):
            pilot.worker(SimpleNamespace(output=str(out),window='period_4',method='cat_history'))
        self.assertEqual(calls[0]['iterations'],9)
        self.assertNotIn('eval_set',calls[1])
        r=pilot.read(job/'result.json')
        self.assertTrue(r['final_fixed_refit'])
        self.assertFalse(r['confirmation_labels_consumed_by_fit'])

if __name__=='__main__': unittest.main()
