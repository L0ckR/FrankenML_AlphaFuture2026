"""Recipe provenance at time-driven search capacity; pure metadata only."""
import copy
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from frankenml_search import recipe_lineage


def row(identifier, parent=None, refs=(), origin="builtin"):
    return {"trial_id": identifier, "origin": origin,
            "candidate": {"parent_id": parent, "reference_ids": list(refs)}}


def chain(length=1501):
    return [row(f"t{i}", f"t{i-1}" if i else None) for i in range(length)]


class LineageCapacityTests(unittest.TestCase):
    def test_more_than_1200_builtin_ancestors_resolve_without_recursion(self):
        history = chain()
        before = copy.deepcopy(history)
        result = recipe_lineage(history[-1], history)
        self.assertTrue(result["pure_builtin"])
        self.assertFalse(result["contains_llm"])
        self.assertEqual(result["origins"], ["builtin"])
        self.assertEqual(result["unresolved_ancestor_ids"], [])
        self.assertEqual(history, before)

    def test_deep_llm_ancestor_cannot_be_lost_from_builtin_descendants(self):
        history = chain()
        history[2]["origin"] = "llm"
        result = recipe_lineage(history[-1], history)
        self.assertFalse(result["pure_builtin"])
        self.assertTrue(result["contains_llm"])
        self.assertEqual(result["origins"], ["builtin", "llm"])
        self.assertEqual(result["unresolved_ancestor_ids"], [])

    def test_long_cycle_fails_closed_and_retains_known_llm_provenance(self):
        history = chain()
        history[0]["candidate"]["parent_id"] = "t1200"
        history[2]["origin"] = "llm"
        result = recipe_lineage(history[-1], history)
        self.assertFalse(result["pure_builtin"])
        self.assertTrue(result["contains_llm"])
        self.assertEqual(result["unresolved_ancestor_ids"], ["t1200"])

    def test_unknown_and_malformed_references_fail_closed_in_deep_chain(self):
        history = chain()
        history[0]["candidate"]["reference_ids"] = ["missing", 4, {"bad": "reference"}, None]
        result = recipe_lineage(history[-1], history)
        self.assertFalse(result["pure_builtin"])
        self.assertFalse(result["contains_llm"])
        self.assertEqual(result["unresolved_ancestor_ids"], ["invalid_ancestor_reference", "missing"])

    def test_shared_dag_references_are_not_mistaken_for_active_cycles(self):
        history = [row("root"), row("left", "root"), row("right", "root"),
                   row("tip", "left", refs=["right", "root", "left"])]
        result = recipe_lineage(history[-1], history)
        self.assertTrue(result["pure_builtin"])
        self.assertEqual(result["unresolved_ancestor_ids"], [])
        history[2]["origin"] = "llm"
        result = recipe_lineage(history[-1], history)
        self.assertFalse(result["pure_builtin"])
        self.assertTrue(result["contains_llm"])

    def test_reference_only_llm_branch_is_resolved_beyond_deep_parent_chain(self):
        history = chain()
        history.append(row("code_source", origin="llm"))
        history[-2]["candidate"]["reference_ids"] = ["code_source"]
        result = recipe_lineage(history[-2], history)
        self.assertTrue(result["contains_llm"])
        self.assertFalse(result["pure_builtin"])
        self.assertEqual(result["unresolved_ancestor_ids"], [])

    def test_current_record_overrides_saved_duplicate_and_origin_fallback_is_preserved(self):
        saved = row("current", origin="llm")
        current = row("current")
        self.assertTrue(recipe_lineage(current, [saved])["pure_builtin"])
        del current["origin"]
        current["candidate"]["origin"] = "llm"
        self.assertTrue(recipe_lineage(current, [saved])["contains_llm"])
        current["origin"] = None  # Explicit unknown origin overrides candidate metadata.
        result = recipe_lineage(current, [saved])
        self.assertFalse(result["pure_builtin"])
        self.assertFalse(result["contains_llm"])
        self.assertEqual(result["origins"], ["unknown"])

    def test_anonymous_root_and_self_cycle_keep_previous_guard_semantics(self):
        anonymous = {"origin": "builtin", "candidate": {"reference_ids": ["source"]}}
        self.assertTrue(recipe_lineage(anonymous, [row("source")])["pure_builtin"])
        cyclic = row("self", "self")
        result = recipe_lineage(cyclic, [])
        self.assertFalse(result["pure_builtin"])
        self.assertEqual(result["unresolved_ancestor_ids"], ["self"])


if __name__ == "__main__":
    unittest.main()
