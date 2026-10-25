"""Check independently specified metric contracts used by the external audit."""
import importlib.util
import math
from pathlib import Path
import unittest

import numpy as np
import pandas as pd


PATH = Path(__file__).resolve().parents[1] / "scripts/run_external_benchmark.py"
SPEC = importlib.util.spec_from_file_location("external_metrics", PATH)
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


class ExternalMetricTests(unittest.TestCase):
    def score(self, meta, y, pred, test=None):
        return MODULE.score_values(meta, np.asarray(y), np.asarray(pred), pd.DataFrame(),
                                   pd.DataFrame() if test is None else test)

    def test_rmse_on_supplied_log_scale(self):
        result = self.score({"metric": "rmse"}, [10., 12.], [11., 11.])
        self.assertEqual(result["rmse"], 1.)

    def test_rmsle_uses_log1p_and_rejects_negative_predictions(self):
        result = self.score({"metric": "rmsle"}, [0., 3.], [1., 1.])
        self.assertAlmostEqual(result["rmsle"], math.log(2))
        with self.assertRaisesRegex(ValueError, "no evaluator clipping"):
            self.score({"metric": "rmsle"}, [0., 3.], [-1., 1.])

    def test_binary_positive_label_and_anomaly_score_contract(self):
        meta = {"metric": "roc_auc", "task_type": "classification", "positive_class": ">50K"}
        self.assertEqual(self.score(meta, ["<=50K", ">50K"], [.1, .9])["roc_auc"], 1.)
        with self.assertRaises(ValueError):
            self.score(meta, ["<=50K", ">50K"], [-3., 5.])
        meta["task_type"] = "anomaly_detection"
        self.assertEqual(self.score(meta, ["<=50K", ">50K"], [-3., 5.])["roc_auc"], 1.)

    def test_multiclass_probability_columns_and_normalization(self):
        meta = {"metric": "log_loss", "class_labels": ["1", "2", "3"]}
        self.assertAlmostEqual(self.score(meta, ["1", "2", "3"],
                                        [[.8, .1, .1], [.1, .8, .1], [.1, .1, .8]])["log_loss"], -math.log(.8))
        with self.assertRaisesRegex(ValueError, "sum to one"):
            self.score(meta, ["1", "2", "3"], np.full((3, 3), .5))

    def test_ndcg_exponential_gain_query_average_and_degenerate_queries(self):
        # q0 reversed: DCG=3+7/log2(3), ideal=7+3/log2(3).
        # q1 has zero ideal gain; q2 is a singleton. Both score 1 by this protocol.
        expected = ((3 + 7 / math.log2(3)) / (7 + 3 / math.log2(3)) + 2) / 3
        test = pd.DataFrame({"query_id": [0, 0, 1, 1, 2]})
        result = self.score({"metric": "ndcg_at_10", "group_column": "query_id"},
                            [3, 2, 0, 0, 2], [.1, .9, .8, .2, .5], test)
        self.assertAlmostEqual(result["ndcg_at_10"], expected)
        self.assertEqual(result["evaluated_queries"], 3)

    def test_multiclass_respects_declared_order_before_sklearn_sorting(self):
        result = self.score({"metric": "log_loss", "class_labels": ["2", "10", "1"]},
                            ["2", "10", "1"], [[.8, .1, .1], [.1, .8, .1], [.1, .1, .8]])
        self.assertAlmostEqual(result["log_loss"], -math.log(.8))

    def test_cluster_labels_are_integers_in_the_declared_range(self):
        meta = {"metric": "silhouette", "n_clusters": 3, "id_columns": ["id"]}
        with self.assertRaisesRegex(ValueError, "integers"):
            self.score(meta, [], [0., .1])
        with self.assertRaisesRegex(ValueError, "outside declared range"):
            self.score(meta, [], [0., 3.])

    def test_nonfinite_predictions_fail_before_scoring(self):
        with self.assertRaisesRegex(ValueError, "Non-finite"):
            self.score({"metric": "rmse"}, [1], [np.nan])


if __name__ == "__main__":
    unittest.main()
