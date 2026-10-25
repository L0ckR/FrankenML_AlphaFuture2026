import importlib.util
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import numpy as np

HERE=Path(__file__).resolve().parent
def load(name,file):
    s=importlib.util.spec_from_file_location(name,HERE/file);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
study=load('v34_study_test','study.py')
runner=load('v34_runner_test','run_study.py')

class StudyControlTests(unittest.TestCase):
    def test_partitions_reject_duplicate_and_omission(self):
        with self.assertRaises(ValueError):
            study.validate_partitions(dict(train_indices=[0,1],valid_indices=[1],confirmation_indices=[],excluded_indices=[]),3)
        out=study.validate_partitions(dict(train_indices=[0,1],valid_indices=[2],confirmation_indices=[],excluded_indices=[]),3)
        self.assertEqual(out[1].tolist(),[2])

    def test_weak_component_can_help_whole_blend(self):
        y=np.array([0.,1.,2.,3.])
        a=np.array([.3,1.3,2.3,3.3]);b=np.array([-.4,.6,1.6,2.6])
        records={'a':dict(valid=a,score=study.score(y,a,'regression'),recipe={'family':'lightgbm'}),
                 'b':dict(valid=b,score=study.score(y,b,'regression'),recipe={'family':'xgboost'})}
        self.assertGreater(records['b']['score'],records['a']['score'])
        chosen=study.ensemble_search(records,y,'regression')
        self.assertLess(chosen['score'],records['a']['score'])
        self.assertIn('b',chosen['weights'])

    def test_fixed_bias_is_carried_to_refit(self):
        r=dict(recipe={'family':'lightgbm','decision_rule':'grouped_oof_bias','base_recipe':{'family':'lightgbm'}},
               best_iteration=7,metadata={'locked_decision_bias':[.1,-.1]})
        got=study.locked_refit_recipe(r)
        self.assertEqual(got['params']['best_iteration'],7)
        self.assertEqual(got['locked_decision_bias'],[.1,-.1])
        self.assertNotIn('params',r['recipe'])

    def test_write_once_receipts(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'receipt.json';runner.write(p,{'passed':False})
            with self.assertRaises(FileExistsError):runner.write(p,{'passed':True})
            self.assertFalse(runner.read(p)['passed'])

    def test_dead_worker_is_terminal_without_retry(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);payload=root/'input.pkl';payload.write_bytes(b'not used')
            p={'modules':{'task':'missing.py'},'source_path':'.','settings':{'seed':3,'threads':1},
               'cases':{'task':{'metadata':{'task_type':'regression'}}}}
            with patch.object(study.subprocess,'Popen') as fake:
                process=fake.return_value;process.wait.return_value=1
                receipt,arr=study.run_fit(root,p,'task',payload,{'family':'linear'},0,.1)
                self.assertFalse(receipt['passed']);self.assertIsNone(arr)
                self.assertEqual(fake.call_count,1)
                self.assertFalse(receipt['automatic_retry'])

if __name__=='__main__':unittest.main()
