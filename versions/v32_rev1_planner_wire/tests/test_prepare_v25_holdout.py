"""Synthetic preparation contracts; no downloads, real labels or models."""
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import prepare_v25_holdout as prep


class PreparationTests(unittest.TestCase):
    def test_question_parse_keeps_text_and_removes_fine_label(self):
        frame=prep.parse_questions(b'DESC:manner How  does it work ?\nENTY:animal Which caf\xe9 cat ?\n')
        self.assertEqual(frame.question.tolist(),['How  does it work ?','Which café cat ?'])
        self.assertEqual(frame.question_type.tolist(),['DESC','ENTY'])
        self.assertEqual(list(frame),['question','question_type'])

    def test_question_schema_failure_is_not_silently_dropped(self):
        for payload in (b'ALIEN:class what\n',b'DESC:manner \n',b'badline\n'):
            with self.subTest(payload=payload),self.assertRaises(ValueError):prep.parse_questions(payload)

    def test_official_test_groups_purge_only_matching_train_questions(self):
        keep,train,test=prep.question_partition([' Café? ', 'CAFE\u0301?', 'Unrelated?'],['café?','New?'])
        self.assertEqual(keep.tolist(),[2])
        self.assertEqual(train[0],train[1]);self.assertEqual(train[0],test[0])
        self.assertEqual(len(test),2)

    def test_numeric_partition_is_deterministic_group_disjoint_and_target_free(self):
        values=np.repeat(np.arange(100,dtype=float).reshape(50,2),2,axis=0)
        groups=prep.exact_numeric_groups(values)
        train,test=prep.group_partition(groups)
        self.assertFalse(set(groups[train])&set(groups[test]))
        repeated=prep.group_partition(groups)
        self.assertTrue(np.array_equal(train,repeated[0]));self.assertTrue(np.array_equal(test,repeated[1]))
        self.assertEqual(sorted(np.r_[train,test].tolist()),list(range(len(values))))
        self.assertEqual(len(test),20)

    def test_numeric_group_signed_zero_and_nonfinite_contract(self):
        self.assertEqual(len(set(prep.exact_numeric_groups([[0.,1.],[-0.,1.]]))),1)
        for value in (float('nan'),float('inf')):
            with self.assertRaises(ValueError):prep.exact_numeric_groups([[value,1.]])

    def test_case_excludes_outer_target_and_evaluator_metadata(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);base=root/'prepared';evaluator=root/'private'
            metadata={'name':'toy','task_type':'classification','metric':'macro_f1','target':'label',
                'output_column':'label','output_kind':'class_labels','class_labels':['A','B'],
                'group_column':'g','text_columns':['text'],'statement':'Synthetic only.','split':{}}
            X=pd.DataFrame({'text':['alpha','beta','gamma','delta'],'g':['a','b','c','d']})
            row=prep.save_case(base,evaluator,'toy',X,np.asarray(['A','B','A','B']),
                np.asarray([0,1]),np.asarray([2,3]),metadata,
                {'text':('text','feature','Text'),'g':('string','group','Non-predictive')})
            case=Path(row['case_directory'])
            self.assertNotIn('label',pd.read_csv(case/'data/test.csv'))
            self.assertNotIn('evaluator',(case/'metadata.json').read_text())
            self.assertFalse(list(case.rglob('*.npz')))
            self.assertEqual(len(pd.read_csv(case/'data/sample_submission.csv')),2)
            with np.load(row['evaluator_path'],allow_pickle=False) as data:
                self.assertEqual(data['y_true'].tolist(),['A','B'])
            with self.assertRaises(FileExistsError):
                prep.save_case(base,evaluator,'toy',X,np.asarray(['A','B','A','B']),
                    np.asarray([0,1]),np.asarray([2,3]),metadata,{})


if __name__=='__main__':unittest.main()
