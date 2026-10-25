"""Category support controls only automatic temporal compound hypotheses."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from frankenml_engine import Engine
from frankenml_search import ExperimentGraph, sanitize


class CategorySupportTests(unittest.TestCase):
    def test_unknown_or_unmeasured_support_is_conservative(self):
        self.assertFalse(Engine._known_category_support({}))
        self.assertFalse(Engine._known_category_support({"shift": {"categorical": [{}]}}))
        self.assertFalse(Engine._known_category_support({"shift": {"categorical": [
            {"column": "arbitrary_a", "unseen_test_fraction": 0},
            {"column": "arbitrary_b", "unseen_test_fraction": .00001}]}}))
        self.assertTrue(Engine._known_category_support({"shift": {"categorical": [
            {"column": "arbitrary_a", "unseen_test_fraction": 0}]}}))

    def test_compound_candidate_remains_available_on_known_support(self):
        candidate = sanitize({"family": "lightgbm", "features": {"temporal_history": {
            "time_column": "period", "keys": [["entity", "kind"]], "residual_baseline": "last_mean"}}})
        parent = {"trial_id": "parent", "candidate": candidate, "utility": -1.}
        for allow in [False, True]:
            graph = ExperimentGraph("regression", "rmse", "portfolio", 2026,
                                    allow_compound_history_features=allow)
            mutations = graph._mutations(parent, [parent])
            compounds = [c for c in mutations if c["features"].get("category_interactions")
                         and c["features"].get("frequency")]
            self.assertEqual(bool(compounds), allow)
        self.assertNotIn("category_interactions", candidate["features"])

    def test_new_missing_category_has_no_training_support(self):
        profile = {"shift": {"categorical": [{"column": "kind", "unseen_test_fraction": 0}]},
                   "categorical_columns": ["kind"],
                   "missing": {"kind": {"train_fraction": 0, "test_fraction": .1}}}
        self.assertFalse(Engine._known_category_support(profile))
        profile["missing"]["kind"]["train_fraction"] = .05
        self.assertTrue(Engine._known_category_support(profile))


if __name__ == "__main__":
    unittest.main()
