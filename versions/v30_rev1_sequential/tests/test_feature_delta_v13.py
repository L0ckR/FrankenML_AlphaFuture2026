"""Feature evidence must distinguish identity JSON transport from real edits."""
import io
import sys
from pathlib import Path
import unittest

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from frankenml_diagnostics import feature_delta


class FeatureEvidenceTests(unittest.TestCase):
    def test_identity_round_trip_is_not_a_generated_feature_change(self):
        original = pd.DataFrame({'integer': [1., 2., 3.], 'float': [0.123456789123456789, 2., 3.],
                                 'category': pd.Categorical(['a', 'b', None], categories=['a', 'b', 'unused'])})
        decoded = pd.read_json(io.StringIO(original.to_json(orient='split', double_precision=15)), orient='split')
        delta = feature_delta(original, decoded)
        self.assertFalse(delta['changed'])
        self.assertIn('integer', delta['dtype_changed_columns'])

    def test_value_schema_and_missingness_changes_are_observed(self):
        original = pd.DataFrame({'x': [1., 2., 3.], 'z': [1., None, 3.]})
        changed = original.copy()
        changed['x'] = [1., 2.1, 3.]
        changed['z'] = changed['z'].fillna(0.)
        changed['x_squared'] = changed['x'] ** 2
        delta = feature_delta(original, changed)
        self.assertTrue(delta['changed'])
        self.assertEqual(delta['changed_original_columns'], ['x', 'z'])
        self.assertEqual(delta['added_columns'], ['x_squared'])

    def test_bounded_evidence_does_not_claim_unseen_changes(self):
        original = pd.DataFrame({'x': [1., 2., 3.]})
        changed = original.copy()
        changed.loc[2, 'x'] = 10.
        delta = feature_delta(original, changed, max_rows=2)
        self.assertFalse(delta['changed'])
        self.assertEqual(delta['rows_checked'], 2)


if __name__ == '__main__':
    unittest.main()
