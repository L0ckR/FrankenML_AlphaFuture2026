"""Independent references must finish and seal predictions before outer scoring."""
import copy
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import run_v16_references as refs


class ReferenceContractTests(unittest.TestCase):
    def protocol(self, root):
        protocol = {'agent_protocol': str(root / 'agent.json'), 'cases': {'one': {}, 'two': {}}}
        path = root / 'protocol.json'
        refs.agents.write_json(path, protocol)
        return protocol, path

    def completed(self, path, protocol):
        for name in protocol['cases']:
            root = path.parent / 'runs' / name
            root.mkdir(parents=True)
            receipt = {'completed': True, 'case': name, 'protocol_sha256': refs.agents.digest(path),
                       'outer_labels_opened': False, 'submission_sha256': None}
            refs.agents.write_json(root / 'prediction_freeze.json', receipt)
            refs.agents.write_json(root / 'result.json', {**receipt, 'passed_pre_outer': False})

    def test_all_two_references_required_before_any_outer_label_access(self):
        with tempfile.TemporaryDirectory() as directory:
            protocol, path = self.protocol(Path(directory))
            self.completed(path, protocol)
            (path.parent / 'runs/two/result.json').unlink()
            with patch.object(refs, 'verify', return_value=(protocol, {})), patch('numpy.load') as labels:
                with self.assertRaisesRegex(ValueError, 'Every reference completion'):
                    refs.evaluate(SimpleNamespace(protocol=path))
            labels.assert_not_called()
            self.assertFalse((path.parent / 'evaluation_started.json').exists())

    def test_all_six_agent_receipts_required_before_any_outer_label_access(self):
        with tempfile.TemporaryDirectory() as directory:
            protocol, path = self.protocol(Path(directory))
            self.completed(path, protocol)
            with patch.object(refs, 'verify', return_value=(protocol, {})), patch.object(
                    refs.agents, 'completed_runs', side_effect=ValueError('Missing sixth agent receipt')), patch('numpy.load') as labels:
                with self.assertRaisesRegex(ValueError, 'sixth agent'):
                    refs.evaluate(SimpleNamespace(protocol=path))
            labels.assert_not_called()
            self.assertFalse((path.parent / 'evaluation_started.json').exists())

    def test_frozen_predictions_cannot_change_even_after_failed_refit(self):
        with tempfile.TemporaryDirectory() as directory:
            protocol, path = self.protocol(Path(directory))
            self.completed(path, protocol)
            full = path.parent / 'runs/one/full'
            full.mkdir()
            prediction = full / 'submission.csv'
            prediction.write_text('id,target\na,1\n')
            for name in ('result.json', 'prediction_freeze.json'):
                p = full.parent / name
                value = refs.agents.read_json(p)
                value['submission_sha256'] = refs.agents.digest(prediction)
                refs.agents.write_json(p, value)
            self.assertEqual(len(refs.completed_references(path, protocol)), 2)
            prediction.write_text('id,target\na,2\n')
            with self.assertRaisesRegex(ValueError, 'prediction freeze mismatch'):
                refs.completed_references(path, protocol)

    def test_evaluation_lock_prevents_rescoring_after_crash(self):
        with tempfile.TemporaryDirectory() as directory:
            protocol, path = self.protocol(Path(directory))
            self.completed(path, protocol)
            (path.parent / 'evaluation_started.json').write_text('{}')
            with patch.object(refs, 'verify', return_value=(protocol, {})), patch.object(
                    refs.agents, 'completed_runs', return_value={}), patch('numpy.load') as labels:
                with self.assertRaises(FileExistsError):
                    refs.evaluate(SimpleNamespace(protocol=path))
            labels.assert_not_called()

    def test_macro_f1_uses_declared_string_labels_instead_of_numeric_scores(self):
        meta = {'metric': 'macro_f1', 'class_labels': ['a', 'b', 'c']}
        labels = refs.values(np.array([[.1, .8, .1], [.7, .2, .1]]), meta)
        self.assertEqual(labels.tolist(), ['b', 'a'])
        score = refs.agents.metric_values(meta, np.array(['b', 'c']), labels, None, None)
        self.assertAlmostEqual(score['macro_f1'], 1 / 3)
        with self.assertRaises(ValueError):
            refs.values(np.array([.1, .9]), meta)
        with self.assertRaises(ValueError):
            refs.values(np.array([[np.nan, .8, .2]]), meta)

    def test_temporal_split_has_only_earlier_training_rows(self):
        frame = pd.DataFrame({'period': [1, 3, 2, 3, 1], 'x': range(5)})
        meta = {'metric': 'rmse', 'split': {'time_column': 'period'}}
        a, b, info = refs.inner_split(frame, np.arange(5), meta, 20261025)
        self.assertLess(frame.iloc[a].period.max(), frame.iloc[b].period.min())
        self.assertEqual(b.tolist(), [1, 3])
        self.assertEqual(info['exact_feature_group_overlap'], 0)

    def test_group_split_is_deterministic_duplicate_disjoint_and_never_retries_rare_class(self):
        frame = pd.DataFrame({'x': np.repeat(np.arange(30), 2)})
        meta = {'metric': 'rmse'}
        a, b, _ = refs.inner_split(frame, np.arange(60), meta, 20261025)
        aa, bb, _ = refs.inner_split(frame, np.arange(60), meta, 20261025)
        self.assertEqual(a.tolist(), aa.tolist())
        self.assertEqual(b.tolist(), bb.tolist())
        self.assertFalse(set(frame.iloc[a].x) & set(frame.iloc[b].x))
        y = np.zeros(60, dtype=int)
        y[-1] = 1
        with self.assertRaisesRegex(ValueError, 'Missing class'):
            refs.inner_split(frame, y, {'metric': 'macro_f1', 'class_labels': ['a', 'b']}, 20261025)

    def test_full_refit_receipt_requires_selected_trees_all_rows_and_prediction_hash(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'submission.csv'
            path.write_text('id,target\na,1\n')
            case = {'metadata': {'train_rows': 100, 'test_rows': 1}}
            full = {'completed': True, 'fit': {'full_refit_complete': True, 'actual_training_rows': 100,
                'actual_test_rows': 1, 'selected_trees': 23, 'requested_selected_trees': 23,
                'serialization_prediction_consistent': True, 'csv_sha256': refs.agents.digest(path)}}
            self.assertTrue(all(refs.refit_checks(full, case, 23, path).values()))
            for field, value in [('selected_trees', 22), ('actual_training_rows', 80),
                                 ('csv_sha256', 'wrong'), ('full_refit_complete', False)]:
                bad = copy.deepcopy(full)
                bad['fit'][field] = value
                self.assertFalse(all(refs.refit_checks(bad, case, 23, path).values()))

    def test_freeze_rejects_outer_evaluation_that_has_already_started(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'agent_protocol.json'
            (path.parent / 'evaluation_started.json').write_text('{}')
            with patch.object(refs.agents, 'verify_protocol', return_value={}):
                with self.assertRaisesRegex(ValueError, 'already started'):
                    refs.freeze(SimpleNamespace(agent_protocol=path))


if __name__ == '__main__':
    unittest.main()
