"""Regression tests for measured-selection and original search contracts."""
import copy
import json
from pathlib import Path
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd

from frankenml.ensemble import convex_ensemble
from frankenml.journal import atomic_json, fingerprint
from frankenml.search import ExperimentGraph, initial_portfolio
from frankenml.engine import Engine


class EvidenceAndSearchTests(unittest.TestCase):
    def test_vector_json_and_atomic_failure(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "selection.json"
            atomic_json(path, {"weights": np.array([.25, .75]), "score": np.float64(2.)})
            before = path.read_bytes()
            self.assertEqual(json.loads(before)["weights"], [.25, .75])
            with self.assertRaises(ValueError):
                atomic_json(path, {"score": float("nan")})
            self.assertEqual(path.read_bytes(), before)

    def test_new_feature_request_has_distinct_identity(self):
        base = initial_portfolio("regression", "rmse")[0]
        requested = {**base, "feature_request": "Add the row-wise product of two input columns"}
        self.assertNotEqual(fingerprint(base), fingerprint(requested))
        self.assertEqual(fingerprint(base), fingerprint({**base, "hypothesis": "Renamed", "parent_id": "t9"}))

    def test_external_queue_survives_one_selection(self):
        graph = ExperimentGraph("regression", "rmse", "graph", 2026)
        for i, c in enumerate(graph.drafts[:3]):
            graph.seen.add(fingerprint(c))
            graph.observe({"trial_id": f"t{i}", "candidate": c, "status": "ok", "utility": -10.-i,
                           "elapsed_seconds": 2., "score": 10.+i})
        a, b = copy.deepcopy(graph.drafts[0]), copy.deepcopy(graph.drafts[0])
        a["params"]["reg_lambda"], b["params"]["reg_lambda"] = 3.21, 4.32
        graph.enqueue([a, b])
        first = graph.next(.1, 1000)
        self.assertEqual(fingerprint(first), fingerprint(a))
        self.assertEqual(len(graph.external), 1)
        self.assertEqual(fingerprint(graph.next(.1, 1000)), fingerprint(b))

    def test_convex_ensemble_keeps_single_best_feasible(self):
        y = np.array([0., 1., 2., 3.])
        predictions = [y + 1, y - 1, y + 5]
        result = convex_ensemble(y, predictions, "rmse", 2)
        self.assertLessEqual(result["score"], result["single_best_score"])
        self.assertAlmostEqual(float(result["weights"].sum()), 1.)
        self.assertTrue(np.all(result["weights"] >= 0))
        self.assertLessEqual(np.count_nonzero(result["weights"]), 2)
        self.assertLess(result["score"], 1e-8)

    def test_metric_failure_cannot_become_a_successful_trial(self):
        with tempfile.TemporaryDirectory() as d:
            e = Engine.__new__(Engine)
            e.directory = Path(d)
            e.package_root = Path(__file__).resolve().parents[1]
            e.split_hash = "fixed"
            e.task = SimpleNamespace(X_test=pd.DataFrame({"x": [3., 4.]}),
                y=np.array([0, 1, 2, 0]), task_type="classification", metric="roc_auc", classes=[0, 1, 2])
            e.train_idx, e.valid_idx = np.array([0, 1]), np.array([2, 3])
            e.y_valid = np.array([0, 1])  # class 2 is absent: macro AUC is undefined
            e.config = SimpleNamespace(seed=2026, threads=1, memory_mb=2048)
            e.peak_worker_mb = 0
            e.journal = SimpleNamespace(emit=lambda *a, **kw: None)
            e.remaining = lambda: 100
            e._frames = lambda *a: [pd.DataFrame({"x": [1., 2.]})] * 3

            def fake_worker(request_path, directory, package_root, **kw):
                pred = np.full((2, 3), 1. / 3)
                np.savez(directory / "predictions.npz", valid_pred=pred, test_pred=pred)
                atomic_json(directory / "result.json", {"best_iteration": 1})
                return {"status": "ok", "returncode": 0, "peak_rss_mb": 1}

            candidate = initial_portfolio("classification", "roc_auc")[0]
            with patch("frankenml.engine.run_worker", side_effect=fake_worker):
                record, valid, test = e.run_trial(candidate, "metric_error", 20)
            self.assertEqual(record["status"], "failed")
            self.assertIsNone(record["score"])
            self.assertIsNone(valid)
            self.assertIsNone(test)

    def test_partial_refit_preserves_unfinished_members_and_weights(self):
        with tempfile.TemporaryDirectory() as d:
            e = Engine.__new__(Engine)
            e.directory = Path(d)
            e.config = SimpleNamespace(refit=True)
            e.remaining = lambda: 100
            candidate = initial_portfolio("regression", "rmse")[0]
            state = {"score": 1., "postprocess": {"kind": "identity"}, "members": [
                {"trial_id": "a", "weight": .6, "candidate": candidate, "best_iteration": 20, "trial_seconds": 1},
                {"trial_id": "b", "weight": .4, "candidate": candidate, "best_iteration": 20, "trial_seconds": 1}]}
            e.select = lambda **kw: state
            e.successes = [({"trial_id": "a"}, None, np.array([10., 20.])),
                           ({"trial_id": "b"}, None, np.array([30., 40.]))]
            e.run_trial = lambda c, t, a, full: (({"status": "timeout"}, None, None)
                if t == "refit_a" else ({"status": "ok"}, None, np.array([50., 60.])))
            writes = []
            e._write = lambda prediction, *a: writes.append(prediction)
            e.finalize()
            self.assertEqual(len(writes), 1)
            np.testing.assert_allclose(writes[0], .6 * np.array([10., 20.]) + .4 * np.array([50., 60.]))


if __name__ == "__main__":
    unittest.main()
