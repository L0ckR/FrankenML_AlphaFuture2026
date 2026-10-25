"""Wall-clock follow-up reservations, using mocked workers and planner only."""
import copy
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_research_tools_v16 as fixtures


class ResearchFeedbackWallTests(unittest.TestCase):
    def engine(self, directory, remaining):
        engine = fixtures.EngineResearchTests().engine(directory)
        engine.config.seconds = 3000
        engine.config.trial_seconds = 600
        engine.reserve = lambda: 80.
        engine._review_wall_reserve = lambda: 180.
        engine.graph.expected_cost = lambda candidate: 10.
        del engine._llm_allowance
        clock = [100.]
        engine.remaining = lambda: remaining - (clock[0] - 100.)
        return engine, clock

    def test_secondary_fits_declined_when_they_would_strand_feedback(self):
        with tempfile.TemporaryDirectory() as directory:
            engine, clock = self.engine(directory, 400.)
            engine.run_trial = Mock()
            with patch("frankenml_engine.time.monotonic", side_effect=lambda: clock[0]):
                engine._research_action(fixtures.EngineResearchTests().action())
            engine.run_trial.assert_not_called()
            result = engine.research_results[-1]
            self.assertEqual(result["status"], "unavailable")
            self.assertIn("feedback", result["reason"])
            self.assertGreaterEqual(engine._llm_allowance(), 20.)

    def test_full_tool_allowance_still_leaves_feedback_and_a_model_trial(self):
        with tempfile.TemporaryDirectory() as directory:
            engine, clock = self.engine(directory, 700.)
            fold = {"fold_id": "one", "split_hash": "fake",
                    "train_idx": np.arange(12), "valid_idx": np.arange(12, 20)}
            def fit(candidate, trial_id, allowance, **kwargs):
                clock[0] += allowance
                return {"status": "ok", "score": 1.}, None, None
            engine.run_trial = Mock(side_effect=fit)
            with patch("frankenml_engine.time.monotonic", side_effect=lambda: clock[0]), \
                    patch("frankenml_engine.secondary_splits", return_value=([fold], {})):
                engine._research_action(fixtures.EngineResearchTests().action())
            self.assertEqual(engine.run_trial.call_count, 2)
            self.assertEqual(engine.research_results[-1]["status"], "ok")
            self.assertGreaterEqual(engine._llm_allowance(), 180.)
            clock[0] += 180.  # A full-duration feedback call, including retries.
            self.assertGreaterEqual(engine.remaining() - engine._search_reserve() - 8.,
                                    engine._followup_fit_reserve())

    def test_tool_result_is_read_before_control_returns_to_builtin_search(self):
        with tempfile.TemporaryDirectory() as directory:
            engine = fixtures.EngineResearchTests().engine(directory)
            contexts = []
            def propose(*args, **kwargs):
                contexts.append(copy.deepcopy(kwargs["context"]))
                engine.planner.pending_research_actions = (
                    [{"tool": "inspect_trial", "trial_id": "t0"}] if len(contexts) == 1 else [])
                return []
            engine.planner.propose.side_effect = propose
            engine.run_trial = Mock()
            self.assertTrue(engine._ask())
            self.assertEqual(len(contexts), 2)
            self.assertEqual(contexts[-1]["research_results"][-1]["action"]["trial_id"], "t0")
            engine.run_trial.assert_not_called()

    def test_two_call_budget_releases_impossible_coder_and_allows_planning(self):
        with tempfile.TemporaryDirectory() as directory:
            engine = fixtures.EngineResearchTests().engine(directory)
            engine.config.llm_features = True
            engine._coding_phase_attempted = False
            engine.planner.max_calls = 2
            engine.planner.budget_status = lambda: {"can_start_codegen": False}
            engine.planner.propose.return_value = []
            engine._ask()
            engine.planner.propose.assert_called_once()
            self.assertFalse(engine._coding_phase_attempted)
            self.assertTrue(engine._coding_phase_budget_released)
            self.assertEqual(engine._coding_phase_outcome, "insufficient_hypothesis_and_coder_budget")
            self.assertEqual(engine.planner.max_calls, 2)

    def test_slow_request_cannot_start_even_inspection_without_feedback_wall(self):
        with tempfile.TemporaryDirectory() as directory:
            engine, clock = self.engine(directory, 300.)
            def propose(*args, **kwargs):
                clock[0] += args[3]
                engine.planner.calls += 1
                engine.planner.pending_research_actions = [{"tool": "inspect_trial", "trial_id": "t0"}]
                return []
            engine.planner.propose.side_effect = propose
            self.assertFalse(engine._ask())
            self.assertEqual(engine.planner.propose.call_count, 1)
            self.assertEqual(engine.research_results, [])
            skipped = [call for call in engine.journal.emit.call_args_list
                       if call.args[0] == "research_action_skipped"]
            self.assertEqual(len(skipped), 1)
            self.assertEqual(skipped[0].kwargs["reason"], "ordinary_feedback_wall_budget")


if __name__ == "__main__":
    unittest.main()
