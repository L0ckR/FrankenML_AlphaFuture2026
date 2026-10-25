"""Synthetic checks for non-predictive supervised grouping and time boundaries."""
from pathlib import Path
import os
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from frankenml_data import load_task, make_split
from frankenml_validation import secondary_splits


class DeclaredGroupTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.env = patch.dict(os.environ, {"FRANKEN_METRIC": "", "FRANKEN_TARGET": ""})
        self.env.start()

    def tearDown(self):
        self.env.stop()
        self.tmp.cleanup()

    def case(self, *, classification=False, temporal=False, one_group=False):
        if temporal:
            groups = list("abcdefghijkl") + ["a", "b", "u", "v", "w", "x"]
            frame = pd.DataFrame({"value": np.arange(18), "period": np.repeat([1, 2, 3], 6), "batch": groups})
            test = pd.DataFrame({"value": [80, 81], "period": [4, 4], "batch": ["new_a", "new_b"]})
        else:
            # Duplicate 0/1 and 2/3, explicit group 1/2: all four form one component.
            frame = pd.DataFrame({"value": [1, 1, 2, 2] + list(range(3, 39)),
                                  "batch": ["NA", "001", "001", "other"] + [f"g{i}" for i in range(36)]})
            test = pd.DataFrame({"value": [80, 81], "batch": ["new_a", "new_b"]})
        if one_group:
            frame["batch"] = "one"
        frame.insert(0, "row_id", [f"r{i}" for i in range(len(frame))])
        test.insert(0, "row_id", ["test0", "test1"])
        frame["target"] = np.arange(len(frame)) % 2 if classification else np.arange(len(frame)) * .3
        data = self.root / "data"
        data.mkdir(exist_ok=True)
        frame.to_csv(data / "train.csv", index=False)
        test.to_csv(data / "test.csv", index=False)
        test[["row_id"]].assign(target=0.).to_csv(data / "sample_submission.csv", index=False)
        dictionary = [("row_id", "id", "string"), ("batch", "group", "string"),
                      ("value", "feature", "numeric"), ("target", "target", "numeric")]
        if temporal:
            dictionary.append(("period", "time", "numeric"))
        pd.DataFrame(dictionary, columns=["feature", "role", "dtype"]).to_csv(data / "data_dictionary.csv", index=False)
        path = self.root / "task.md"
        path.write_text("Task type: " + ("classification. Primary metric: ROC_AUC. Output probability of class 1." if classification else "regression. Primary metric: RMSE.") +
                        " Keep complete batch groups together; batch is never a predictor. Write submission.csv.\n")
        return path

    def test_loader_excludes_group_and_preserves_lexical_values(self):
        task = load_task(self.case())
        self.assertNotIn("batch", task.X)
        self.assertNotIn("batch", task.X_test)
        self.assertEqual(task.task_metadata["group_column"], "batch")
        self.assertEqual(task.groups[:4].tolist(), ["NA", "001", "001", "other"])
        self.assertEqual(task.test_groups.tolist(), ["new_a", "new_b"])

    def test_transitive_groups_and_duplicates_stay_disjoint_deterministically(self):
        for classification in [False, True]:
            with self.subTest(classification=classification):
                task = load_task(self.case(classification=classification))
                left, right, info = make_split(task, seed=16)
                a, b, again = make_split(task, seed=16)
                np.testing.assert_array_equal(left, a)
                np.testing.assert_array_equal(right, b)
                self.assertEqual(info, again)
                self.assertEqual(info["kind"], "declared_group_holdout")
                self.assertFalse(set(task.groups[left]) & set(task.groups[right]))
                hashes = pd.util.hash_pandas_object(task.X, index=False).to_numpy()
                self.assertFalse(set(hashes[left]) & set(hashes[right]))
                self.assertTrue(set(range(4)) <= set(left) or set(range(4)) <= set(right))
                self.assertEqual(info["details"]["component_overlap"], 0)

    def test_temporal_boundary_is_preserved_and_overlapping_groups_purged(self):
        task = load_task(self.case(temporal=True))
        left, right, info = make_split(task, seed=16)
        self.assertEqual(info["kind"], "temporal_last_period")
        self.assertLess(task.X.period.iloc[left].max(), task.X.period.iloc[right].min())
        self.assertFalse(set(task.groups[left]) & set(task.groups[right]))
        self.assertEqual(info["details"]["training_rows_purged_for_declared_groups"], 2)
        self.assertEqual(info["excluded_rows"], 2)

    def test_temporal_infeasibility_never_falls_back_to_random(self):
        task = load_task(self.case(temporal=True, one_group=True))
        with self.assertRaisesRegex(ValueError, "no random fallback"):
            make_split(task, seed=16)

    def test_single_connected_component_rejected(self):
        task = load_task(self.case(one_group=True))
        with self.assertRaisesRegex(ValueError, "one component"):
            make_split(task, seed=16)

    def test_missing_or_ambiguous_group_contract_rejected(self):
        path = self.case()
        train_path = path.parent / "data/train.csv"
        frame = pd.read_csv(train_path, keep_default_na=False)
        frame.loc[0, "batch"] = " "
        frame.to_csv(train_path, index=False)
        with self.assertRaisesRegex(ValueError, "group.*missing"):
            load_task(path)
        path = self.case()
        dictionary = path.parent / "data/data_dictionary.csv"
        schema = pd.read_csv(dictionary)
        schema.loc[schema.feature.eq("value"), "role"] = "group"
        schema.to_csv(dictionary, index=False)
        with self.assertRaisesRegex(ValueError, "one declared group"):
            load_task(path)

    def test_loaded_group_contract_reaches_secondary_validation(self):
        task = load_task(self.case())
        left, right, info = make_split(task, seed=16)
        folds, metadata = secondary_splits(task.X, task.y, task.task_type, left, right, info, 16, groups=task.groups)
        self.assertTrue(metadata["available"])
        for fold in folds:
            a, b = fold["train_idx"], fold["valid_idx"]
            self.assertFalse(set(task.groups[a]) & set(task.groups[b]))
            self.assertTrue(set(a) | set(b) <= set(left))
            self.assertFalse((set(a) | set(b)) & set(right))


if __name__ == "__main__":
    unittest.main()
