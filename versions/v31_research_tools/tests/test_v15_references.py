from __future__ import annotations

from argparse import Namespace
import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import run_v15_references as reference


class IndependentV15ReferenceTests(unittest.TestCase):
    def make_case(self, base, name="unseen"):
        path = base / "cases" / name
        data = path / "data"
        data.mkdir(parents=True)
        meta = {"name": name, "task_type": "anomaly_detection", "metric": "roc_auc", "target": None,
                "id_columns": ["row_id"], "output_column": "anomaly_score", "positive_class": 1}
        (path / "metadata.json").write_text(json.dumps(meta))
        (path / "task.md").write_text("Unsupervised anomaly detection, no labels.")
        pd.DataFrame({"row_id": ["a", "b", "c"], "measurement": [1., 2., 3.]}).to_csv(data / "train.csv", index=False)
        pd.DataFrame({"row_id": ["d", "e"], "measurement": [4., 5.]}).to_csv(data / "test.csv", index=False)
        pd.DataFrame({"row_id": ["d", "e"], "anomaly_score": [0., 0.]}).to_csv(data / "sample_submission.csv", index=False)
        pd.DataFrame({"feature": ["row_id", "measurement"], "role": ["id", "feature"],
                      "dtype": ["string", "numeric"]}).to_csv(data / "data_dictionary.csv", index=False)
        truth = base / "evaluator" / f"{name}.npz"
        truth.parent.mkdir(exist_ok=True)
        # Deliberately not a valid numpy archive: freeze must hash only.
        truth.write_bytes(b"unread evaluator test sentinel")
        return path

    def freeze(self, base, paths):
        archive = base / "agent.zip"
        archive.write_bytes(b"immutable fake release")
        output = base / "references"
        with contextlib.redirect_stdout(io.StringIO()):
            reference.freeze(Namespace(case=paths, archive=archive, output_root=output,
                                       seed=23, seconds=1200, threads=4))
        return output / "reference_protocol.json"

    def test_anomaly_primary_is_fixed_and_no_prevalence_target(self):
        first = reference.recipe_contract({"task_type": "anomaly_detection", "metric": "roc_auc", "name": "arbitrary"})
        second = reference.recipe_contract({"task_type": "anomaly_detection", "metric": "roc_auc", "name": "another",
                                             "contamination": .5, "outer_best_method": "lof"})
        self.assertEqual(first, second)
        self.assertEqual(first["primary_method"], "if_ecod_rank")
        self.assertFalse(first["labels_used_for_fit_or_selection"])
        self.assertIn("ledoit_wolf_mahalanobis", first["methods"])

    def test_numeric_and_rank_contenders_are_preregistered(self):
        contract = reference.recipe_contract({"task_type": "regression", "metric": "rmse"})
        self.assertEqual(len(contract["recipes"]), 8)
        self.assertEqual({r["family"] for r in contract["recipes"]}, {"lightgbm", "catboost", "extra_trees", "xgboost", "svr"})
        ranking = reference.recipe_contract({"task_type": "ranking", "metric": "ndcg_at_10"})
        self.assertEqual(ranking["methods"], ["lightgbm", "catboost", "xgboost"])
        self.assertEqual(ranking["zero_ideal_or_singleton"], 1)

    def test_freeze_hashes_evaluator_without_loading_labels_and_detects_change(self):
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            case = self.make_case(base)
            with patch("numpy.load", side_effect=AssertionError("Labels must remain unopened")):
                protocol = self.freeze(base, [case])
                reference.verify(protocol)
            (case / "data/train.csv").write_text("tampered")
            with self.assertRaisesRegex(ValueError, "Case inputs changed"):
                reference.verify(protocol)

    def test_worker_fit_path_never_loads_evaluator_arrays(self):
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            case = self.make_case(base)
            path = self.freeze(base, [case])
            protocol = reference.verify(path)
            (path.parent / "unseen").mkdir()
            output = ({"if_ecod_rank": np.array([.1, .9])}, "if_ecod_rank", {"labels_used": False})
            with patch("numpy.load", side_effect=AssertionError("Labels must remain unopened")), \
                    patch.object(reference, "anomaly_scores", return_value=output), \
                    patch.object(reference.supervised, "SEED", reference.supervised.SEED), \
                    patch.object(reference.special, "SEED", reference.special.SEED):
                reference.worker(Namespace(case="unseen", protocol=path), protocol)
            receipt = reference.load(path.parent / "unseen/prediction_freeze.json")
            self.assertFalse(receipt["outer_labels_opened"])
            self.assertTrue(receipt["completed"])
            self.assertEqual(receipt["prediction_sha256"], reference.sha(path.parent / "unseen/predictions.npz"))

    def test_evaluate_requires_every_run_to_finish_before_labels(self):
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            path = self.freeze(base, [self.make_case(base, "first"), self.make_case(base, "second")])
            reference.save(path.parent / "first/run_result.json", {"completed": True,
                "protocol_sha256": reference.sha(path), "passed_pre_outer": False})
            # The cross-run agent barrier is tested end-to-end in the benchmark
            # tests. Here isolate the subsequent all-reference completion gate.
            import run_v15_llm_benchmark as benchmark
            protocol = reference.load(path)
            agent_protocol = {"reference_protocol_sha256": reference.sha(path), "cases": protocol["cases"],
                              "archive_sha256": protocol["archive_sha256"]}
            with patch("numpy.load", side_effect=AssertionError("Labels must remain unopened")), \
                    patch.object(benchmark, "verify_protocol", return_value=agent_protocol), \
                    patch.object(benchmark, "completed_agent_runs", return_value={}):
                with self.assertRaises(FileNotFoundError):
                    reference.evaluate(Namespace(protocol=path, agent_protocol=base / "agents/protocol.json"))


if __name__ == "__main__":
    unittest.main()
