"""A proposal's iteration hint must not override measured early stopping."""
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from frankenml_engine import Engine
from frankenml_config import Config
from frankenml_models import _boosting_count, _clean_parameters
from frankenml_search import sanitize


class RefitIterationTests(unittest.TestCase):
    def test_measured_iteration_reaches_worker_after_explicit_hint(self):
        for family in ("lightgbm", "catboost", "xgboost", "extra_trees", "histgb"):
            with self.subTest(family=family), tempfile.TemporaryDirectory() as directory:
                candidate = sanitize({"family": family, "params": {"n_estimators": 1000,
                                                                           "best_iteration": 200}})
                member = {"trial_id": "measured", "candidate": candidate,
                          "best_iteration": 60, "weight": 1., "trial_seconds": 5.}
                engine = Engine.__new__(Engine)
                engine.config = Config(seconds=100)
                engine.directory = Path(directory)
                engine.refit_records = []
                engine.task = SimpleNamespace(X=pd.DataFrame({"x": np.arange(10)}), task_type="regression")
                engine.train_idx = np.arange(8)
                engine.successes = [({"trial_id": "measured", "utility": 1., "elapsed_seconds": 5.,
                                     "candidate": candidate}, None, np.ones(2))]
                engine.best_state = {"members": [member]}
                engine.select = lambda **kwargs: {"members": [member]}
                engine.remaining = lambda: 100.
                observed = []

                def worker(proposal, trial_id, allowance, full):
                    params, ignored = _clean_parameters(family, proposal["params"])
                    self.assertFalse(ignored)
                    observed.append(_boosting_count(params, family, 1000))
                    # No prediction is needed to check the finalizer/worker contract.
                    return {"status": "error", "trial_id": trial_id}, None, None

                engine.run_trial = worker
                engine.finalize()
                self.assertEqual(observed, [60])
                self.assertEqual(candidate["params"]["best_iteration"], 200)


if __name__ == "__main__":
    unittest.main()
