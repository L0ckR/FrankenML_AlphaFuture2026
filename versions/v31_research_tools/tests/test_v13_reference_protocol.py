"""Reference routing and selection are metadata driven, without model fits."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("v13_special_reference", ROOT / "scripts/run_v13_special_reference.py")
reference = importlib.util.module_from_spec(spec)
spec.loader.exec_module(reference)


class V13ReferenceProtocolTests(unittest.TestCase):
    def test_cluster_count_comes_from_contract_not_dataset_name(self):
        a = {"name": "unseen_a", "task_type": "clustering", "metric": "silhouette", "n_clusters": 10}
        b = {**a, "name": "unseen_b"}
        self.assertEqual(reference.recipe_contract(a), reference.recipe_contract(b))
        self.assertEqual(reference.recipe_contract(a)["cluster_counts"], [10])
        self.assertEqual(reference.recipe_contract({k: v for k, v in a.items() if k != "n_clusters"})["cluster_counts"], [2, 3, 5, 8])

    def test_anomaly_primary_is_declared_without_labels(self):
        recipe = reference.recipe_contract({"task_type": "anomaly_detection", "metric": "roc_auc"})
        self.assertEqual(recipe["primary_method"], "if_lof_rank")
        self.assertIn("None", recipe["selection"])
        self.assertEqual(len(recipe["methods"]), 5)

    def test_incompatible_metric_cannot_silently_change_reference_objective(self):
        with self.assertRaisesRegex(ValueError, "task/metric"):
            reference.recipe_contract({"task_type": "ranking", "metric": "rmse"})

    def test_ranking_excludes_roles_and_honors_numeric_category_dictionary(self):
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            (base / "data").mkdir()
            train = pd.DataFrame({"row_id": ["r1", "r2"], "query": ["q", "q"], "item": [10, 20], "age": [21, 22], "relevance": [1, 5]})
            test = pd.DataFrame({"row_id": ["t1", "t2"], "query": ["new", "new"], "item": [20, 30], "age": [23, 24]})
            train.to_csv(base / "data/train.csv", index=False)
            test.to_csv(base / "data/test.csv", index=False)
            pd.DataFrame({"feature": ["item", "age"], "dtype": ["category", "numeric"]}).to_csv(base / "data/data_dictionary.csv", index=False)
            meta = {"task_type": "ranking", "metric": "ndcg_at_10", "target": "relevance", "group_column": "query", "id_columns": ["row_id"]}
            _, _, _, x, held = reference.read_case({"path": str(base), "metadata": meta})
            self.assertEqual(list(x), ["item", "age"])
            self.assertFalse(pd.api.types.is_numeric_dtype(x.item.dtype))
            self.assertEqual(held.item.iloc[1], "30")
            test["relevance"] = [2, 3]
            test.to_csv(base / "data/test.csv", index=False)
            with self.assertRaisesRegex(ValueError, "Outer target"):
                reference.read_case({"path": str(base), "metadata": meta})


if __name__ == "__main__":
    unittest.main()
