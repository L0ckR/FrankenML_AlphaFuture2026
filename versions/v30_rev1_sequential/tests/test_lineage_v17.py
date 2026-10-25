"""Pure builtin pools must not silently include descendants of LLM recipes."""
from pathlib import Path
from types import SimpleNamespace
import copy
import sys
import tempfile
import unittest
from unittest.mock import MagicMock

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from frankenml_engine import Engine
from frankenml_search import ExperimentGraph, recipe_lineage, sanitize


def record(identifier, origin="builtin", parent=None, refs=None):
    return {"trial_id": identifier, "origin": origin, "status": "ok", "utility": -1.,
            "score": 1., "elapsed_seconds": 1.,
            "candidate": {"family": "catboost", "params": {"depth": 6}, "features": {},
                          "origin": origin, "parent_id": parent, "reference_ids": refs or []}}


class LineageTests(unittest.TestCase):
    def test_llm_ancestry_survives_multiple_builtin_mutations(self):
        history = [record("a", "llm"), record("b", parent="a"), record("c", parent="b")]
        result = recipe_lineage(history[-1], history)
        self.assertTrue(result["contains_llm"])
        self.assertFalse(result["pure_builtin"])
        self.assertEqual(result["unresolved_ancestor_ids"], [])

    def test_transferred_llm_features_are_not_a_clean_branch(self):
        history = [record("a", "llm"), record("b"), record("c", parent="b", refs=["a"])]
        self.assertFalse(recipe_lineage(history[-1], history)["pure_builtin"])
        self.assertTrue(recipe_lineage(history[1], history)["pure_builtin"])

    def test_missing_or_cyclic_provenance_fails_closed(self):
        for history in ([record("a", parent="missing")],
                        [record("a", parent="b"), record("b", parent="a")]):
            result = recipe_lineage(history[0], history)
            self.assertFalse(result["pure_builtin"])
            self.assertTrue(result["unresolved_ancestor_ids"])

    def test_mutation_cannot_inherit_measured_execution_metadata(self):
        graph = ExperimentGraph("regression", "rmse", "portfolio", 8)
        parent = record("a")
        parent["candidate"].update(effective_config={"params": {"depth": 123}},
                                    semantic_fingerprint="stale", effective_parent_diff={"stale": True})
        before = copy.deepcopy(parent)
        children = graph._mutations(parent, [parent])
        self.assertTrue(children)
        for child in children:
            for key in ("effective_config", "semantic_fingerprint", "effective_parent_diff"):
                self.assertNotIn(key, child)
            self.assertNotEqual(graph.effective_config(child).get("params", {}).get("depth"), 123)
        self.assertEqual(parent, before)
        self.assertNotIn("effective_config", sanitize(parent["candidate"]))

    def test_guard_excludes_llm_descendant_but_all_pool_can_select_it(self):
        with tempfile.TemporaryDirectory() as directory:
            e = Engine.__new__(Engine)
            e.directory, e.best_state = Path(directory), None
            e.config = SimpleNamespace(ensemble=True, max_models=3, seed=8)
            e.task = SimpleNamespace(task_type="regression", metric="rmse", classes=[],
                                     y=np.arange(12, dtype=float), X=pd.DataFrame({"x": np.arange(12)}))
            e.valid_idx = np.arange(12)
            e.y_valid = e.task.y
            e.records = [record("clean"), record("llm", "llm"), record("child", parent="llm")]
            offsets = [2., 1., 0.]
            for row, offset in zip(e.records, offsets):
                row.update(score=offset, utility=-offset)
            e.successes = [(r, e.y_valid + offset, np.full(3, offset)) for r, offset in zip(e.records, offsets)]
            e._write = MagicMock()
            state = e.select(final=True)
            self.assertEqual(state["selection_guard"]["builtin_pool_trial_ids"], ["clean"])
            self.assertEqual([m["trial_id"] for m in state["members"]], ["child"])
            self.assertAlmostEqual(state["score"], 0.)


if __name__ == "__main__":
    unittest.main()
