"""Native model boundary checks; fake estimators, no fits or API calls."""
from pathlib import Path
import sys
import unittest

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from frankenml_models import ModelBundle, _inverse_target, _probabilities, _predict_transformed
from frankenml_metrics import validate_predictions


class FakeEstimator:
    def __init__(self, output):
        self.output = np.asarray(output)

    def predict(self, X):
        return self.output

    def predict_proba(self, X):
        return self.output


class ModelOutputContractTests(unittest.TestCase):
    def test_nonfinite_regression_never_becomes_a_valid_prediction(self):
        for bad in (np.nan, np.inf, -np.inf):
            for transform in ("none", "log1p", "signed_log1p"):
                with self.subTest(bad=bad, transform=transform):
                    with self.assertRaisesRegex(ValueError, "finite"):
                        _inverse_target(np.array([1., bad]), transform)

    def test_nonfinite_probability_never_becomes_a_valid_distribution(self):
        for bad in (np.nan, np.inf, -np.inf):
            with self.subTest(bad=bad):
                with self.assertRaisesRegex(ValueError, "finite"):
                    _probabilities([[.2, .8], [bad, .5]], 2)

    def test_invalid_probability_range_and_empty_mass_rejected(self):
        for bad in ([[1.2, -.2]], [[0., 0.]], [[.2, 2.]], [[-1., 1.]]):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    _probabilities(bad, 2)

    def test_probability_shape_must_match_declared_vocabulary(self):
        for raw, classes in (([.1, .9], 3), ([[.1, .2, .7]], 2),
                             (np.ones((2, 2, 1)), 2), ([[1.]], 0)):
            with self.subTest(raw=raw, classes=classes):
                with self.assertRaises(ValueError):
                    _probabilities(raw, classes)

    def test_single_class_input_is_not_silently_replaced(self):
        with self.assertRaises(ValueError):
            _probabilities([0., .5], 1)
        np.testing.assert_array_equal(_probabilities([1., 1.], 1), [[1.], [1.]])

    def test_ova_independent_scores_remain_supported(self):
        p = _probabilities([[.8, .6, .2], [.05, .1, .05]], 3)
        np.testing.assert_allclose(p, [[.5, .375, .125], [.25, .5, .25]])
        validate_predictions(p, 2, "classification", 3)

    def test_binary_roundoff_and_global_missing_class_alignment(self):
        p = _probabilities([-.5e-9, 1. + .5e-9], 2)
        np.testing.assert_allclose(p, [[1., 0.], [0., 1.]], atol=1e-10)
        bundle = ModelBundle(None, FakeEstimator([[.2, .8], [.7, .3]]),
                             "classification", 4, np.array([1, 3]), "none")
        p = _predict_transformed(bundle, pd.DataFrame({"x": [0, 1]}))
        np.testing.assert_allclose(p[:, [1, 3]], [[.2, .8], [.7, .3]], atol=1e-10)
        self.assertEqual(p.shape, (2, 4))
        validate_predictions(p, 2, "classification", 4)

    def test_transformed_outputs_restore_expected_raw_scale(self):
        np.testing.assert_allclose(_inverse_target(np.log1p([0., 3., 8.]), "log1p"), [0., 3., 8.])
        np.testing.assert_allclose(_inverse_target([-np.log(4), 0., np.log(4)], "signed_log1p"), [-3., 0., 3.])
        np.testing.assert_array_equal(_inverse_target([[1.], [-2.]], "none"), [1., -2.])

    def test_regression_shape_and_unknown_transform_fail_closed(self):
        for raw in (1., [[1., 2.], [3., 4.]], np.ones((2, 1, 1))):
            with self.subTest(raw=raw):
                with self.assertRaises(ValueError):
                    _inverse_target(raw, "none")
        with self.assertRaises(ValueError):
            _inverse_target([1.], "unknown")

    def test_native_row_mismatch_is_rejected_before_publication(self):
        X = pd.DataFrame({"x": [0, 1]})
        for task, values, classes in (("classification", [[.2, .8]], np.array([0, 1])),
                                      ("regression", [1.], np.array([]))):
            with self.subTest(task=task):
                bundle = ModelBundle(None, FakeEstimator(values), task, 2, classes, "none")
                with self.assertRaisesRegex(ValueError, "rows"):
                    _predict_transformed(bundle, X)

    def test_residual_offset_must_be_finite_and_one_dimensional(self):
        bundle = ModelBundle(None, FakeEstimator([1., 2.]), "regression", 0,
                             np.array([]), "none", target_baseline="last_mean")
        X = pd.DataFrame({"x": [0, 1]})
        for offset in ([0., np.nan], [[0.], [1.]], [np.inf, 0.]):
            with self.subTest(offset=offset):
                with self.assertRaises(ValueError):
                    _predict_transformed(bundle, X, np.asarray(offset))
        np.testing.assert_array_equal(_predict_transformed(bundle, X, np.array([10., 20.])), [11., 22.])


if __name__ == "__main__":
    unittest.main()
