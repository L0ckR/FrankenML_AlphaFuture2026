"""Admission wiring regressions, with in-memory predictions and fake workers."""
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / "src"), str(Path(__file__).resolve().parent)]
import test_controller_v29 as controller
import test_confirmation_engine_v20 as fixtures


class AdmissionIntegrationTests(unittest.TestCase):
    def engine(self, directory):
        return controller.ControllerContracts().engine(directory)

    def test_noncanonical_diagnostic_does_not_suppress_canonical_admission(self):
        with tempfile.TemporaryDirectory() as directory:
            engine, folds, metadata = self.engine(directory)
            diagnostic = fixtures.paired(engine.records[1], engine.records[0])
            diagnostic["action"]["folds"] = 3
            diagnostic["validation_plan"].update(requested_folds=3, requested_folds_complete=False)
            engine.research_results.append(diagnostic)

            def fit(candidate, trial_id, allowance, *, evaluation):
                return {"trial_id": trial_id, "candidate": candidate, "status": "ok",
                        "score": 1. if candidate.get("parent_id") else 2.}, None, None

            with patch("frankenml_engine.secondary_splits", return_value=(folds, metadata)), \
                    patch.object(engine, "run_trial", side_effect=fit) as worker:
                self.assertTrue(engine._automatic_recipe_checks(final=False))
                self.assertEqual(worker.call_count, 4)
            self.assertIn(1, engine._selection_pools()[1])

    def test_invalid_fixed_anchor_cannot_enter_publication_or_expansion(self):
        with tempfile.TemporaryDirectory() as directory:
            engine, _, _ = self.engine(directory)
            engine._admission_anchor_id = "base"
            engine.records[0]["validity"] = {"valid": False}
            _, allowed = engine._selection_pools()
            self.assertNotIn(0, allowed)
            engine._refresh_expansion_gate()
            with self.assertRaises(RuntimeError):
                engine.select(final=True)
            engine._write.assert_not_called()


if __name__ == "__main__":
    unittest.main()
