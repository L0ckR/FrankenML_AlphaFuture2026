from __future__ import annotations

import itertools
from pathlib import Path
import sys
import unittest

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from frankenml_ambiguity import classification_ambiguity


class AmbiguityTests(unittest.TestCase):
    def test_bounds_match_binary_enumeration_and_dominate_multiclass_optimum(self):
        rng = np.random.default_rng(842)
        for _ in range(20):
            groups = np.repeat(np.arange(4), rng.integers(1, 5, size=4))
            y = rng.integers(0, 3, len(groups))
            if len(np.unique(y)) < 3:
                continue
            frame = pd.DataFrame({'observed': groups})
            result = classification_ambiguity(frame, y)
            best_accuracy, best_macro = 0., 0.
            for assignment in itertools.product(range(3), repeat=4):
                pred = np.asarray(assignment)[groups]
                best_accuracy = max(best_accuracy, accuracy_score(y, pred))
                best_macro = max(best_macro, f1_score(y, pred, average='macro', labels=[0, 1, 2], zero_division=0))
            self.assertAlmostEqual(result['empirical_accuracy_upper_bound'], best_accuracy)
            self.assertGreaterEqual(result['optimistic_empirical_macro_f1_upper_bound'] + 1e-12, best_macro)
            for row in result['per_class']:
                c = int(row['label'])
                best_binary = max(f1_score(y == c, np.asarray(a)[groups], zero_division=0)
                                  for a in itertools.product([0, 1], repeat=4))
                self.assertAlmostEqual(row['independent_binary_f1_upper_bound'], best_binary)

    def test_conflicting_missing_and_mixed_features_without_mutation(self):
        x = pd.DataFrame({'value': [np.nan, np.nan, 2., 2., 3.],
                          'category': ['a', 'a', 'b', 'b', 'c']})
        original = x.copy(deep=True)
        result = classification_ambiguity(x, ['x', 'y', 'z', 'z', 'z'])
        self.assertEqual(result['unique_feature_groups'], 3)
        self.assertEqual(result['duplicate_rows'], 2)
        self.assertEqual(result['conflicting_feature_groups'], 1)
        self.assertEqual(result['conflicting_rows'], 2)
        self.assertEqual(result['empirical_accuracy_upper_bound'], .8)
        self.assertIn('not validation/test', result['interpretation'])
        pd.testing.assert_frame_equal(x, original)

    def test_no_features_is_one_indivisible_group(self):
        result = classification_ambiguity(pd.DataFrame(index=range(5)), [0, 0, 0, 1, 1])
        self.assertEqual(result['unique_feature_groups'], 1)
        self.assertEqual(result['empirical_accuracy_upper_bound'], .6)
        self.assertAlmostEqual(result['optimistic_empirical_macro_f1_upper_bound'], (.75 + 4/7)/2)

    def test_caps_preserve_full_feature_scope_and_sample_reproducibly(self):
        x = pd.DataFrame({'x': np.arange(200), 'z': np.arange(200) % 2})
        r = classification_ambiguity(x, np.arange(200) % 3, max_rows=40, max_cells=30, seed=42)
        self.assertEqual(r['inspected_rows'], 15)
        self.assertTrue(r['row_subsampled'])
        self.assertTrue(r['all_features_used'])
        self.assertEqual(r, classification_ambiguity(x, np.arange(200) % 3, max_rows=40, max_cells=30, seed=42))
        self.assertFalse(classification_ambiguity(x, np.arange(200), max_columns=1)['available'])
        self.assertFalse(classification_ambiguity(x, np.arange(200), max_classes=4)['available'])

    def test_invalid_targets_and_objects_fail_closed(self):
        x = pd.DataFrame({'x': [1, 2, 3]})
        self.assertFalse(classification_ambiguity(x, [0, 1])['available'])
        self.assertFalse(classification_ambiguity(x, [0, None, 1])['available'])
        self.assertFalse(classification_ambiguity(x, [0, 1, 1], max_rows=0)['available'])
        self.assertFalse(classification_ambiguity(pd.DataFrame({'x': [[1], [1]]}), [0, 1])['available'])
        self.assertFalse(classification_ambiguity(x.iloc[:0], [])['available'])


if __name__ == '__main__':
    unittest.main()
