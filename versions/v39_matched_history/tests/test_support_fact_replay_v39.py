"""Exact ZIP metadata replay; no models, original data, provider or evaluator."""
import ast
import copy
import importlib.util
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[3]
spec = importlib.util.spec_from_file_location("_support_v39_audit", ROOT / "scripts/audit_v39_tools.py")
audit = importlib.util.module_from_spec(spec)
spec.loader.exec_module(audit)


class SupportFactReplayTests(unittest.TestCase):
    def setUp(self):
        self.modules = audit.consumer_module().archive_modules(audit.ARCHIVE_PATH, audit.ARCHIVE_SHA256["v39"])
        self.memory, _ = self.modules.__enter__()
        self.addCleanup(self.modules.__exit__, None, None, None)
        import frankenml_context as context
        import frankenml_research as research
        self.context, self.research = context, research
        # Reuse only the literal synthetic fixture constructor; no ancestor
        # imports or path mutations may replace exact archive modules.
        path = ROOT / "versions/v33_adaptive_evidence/tests/test_secondary_v33_provenance.py"
        tree = ast.parse(path.read_text())
        function = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "fixture")
        namespace = {"copy": copy, "sha256": self.memory.sha256}
        exec(compile(ast.Module(body=[function], type_ignores=[]), str(path), "exec"), namespace)
        self.raw, self.sources = namespace["fixture"]()
        self.support = {"requested_baseline": "last_mean", "effective_baseline": "none",
            "fallback_applied": True, "reason": "no_warm_training_rows", "training_periods": 1,
            "training_rows": 100, "warm_training_rows": 0, "cold_training_rows": 100,
            "warm_training_fraction": 0.0, "nonzero_training_baseline_rows": 0,
            "requested_residual_loss": "fair", "effective_loss": "fair",
            "training_target_scale": "original_target", "fair_c_source": "training_raw_target_mad"}
        for source in self.sources:
            source["worker_started"] = True
            source["execution"] = {"status": "ok", "returncode": 0}
            source["metadata"]["temporal_history"]["validation_diagnostics"]["training_support"] = copy.deepcopy(self.support)
        for evaluations in self.raw["evaluations"].values():
            for row in evaluations:
                source = next(r for r in self.sources if r["trial_id"] == row["fit_trial_id"])
                row["temporal_history_diagnostics"] = copy.deepcopy(source["metadata"]["temporal_history"]["validation_diagnostics"])
                row["source_record_sha256"] = self.memory.sha256(source)

    def fixture(self):
        view = self.context.compact_tool_result(self.raw, maximum=50000)
        facts = [r for r in self.research.make_observed_facts({"research_results": [view]})
            if ".training_support." in r["fact_id"]]
        return view, facts

    def test_all_new_secondary_fields_reconstruct_from_exact_physical_metadata(self):
        view, facts = self.fixture()
        self.assertEqual(len(facts), 4 * len(self.support))
        for fact in facts:
            proof = self.memory.verify_secondary_history_fact(fact, view, self.raw, self.sources, {"research_000"})
            self.assertTrue(proof["passed"], proof)

    def test_support_value_resealed_projection_cannot_replace_physical_evidence(self):
        view, _ = self.fixture()
        fold = view["temporal_history_folds"][0]
        fold["history"]["training_support"]["effective_baseline"] = "last_mean"
        fold["provenance"]["projection_sha256"] = self.memory.sha256(fold["history"])
        fact = next(r for r in self.research.make_observed_facts({"research_results": [view]})
            if ":secondary.candidate.secondary_00." in r["fact_id"] and r["fact_id"].endswith("training_support.effective_baseline"))
        proof = self.memory.verify_secondary_history_fact(fact, view, self.raw, self.sources, {"research_000"})
        self.assertFalse(proof["passed"])
        self.assertEqual(proof["reason"], "delivered_diagnostic_projection_mismatch")

    def test_no_verified_result_or_changed_physical_split_cannot_be_cited(self):
        view, facts = self.fixture()
        self.assertFalse(self.memory.verify_secondary_history_fact(facts[0], view, self.raw, self.sources, set())["passed"])
        changed = copy.deepcopy(self.sources)
        bound = self.memory.verify_secondary_history_fact(facts[0], view, self.raw, self.sources, {"research_000"})
        next(row for row in changed if row["trial_id"] == bound["fit_trial_id"])["split_hash"] = "0" * 64
        self.assertFalse(self.memory.verify_secondary_history_fact(facts[0], view, self.raw, changed, {"research_000"})["passed"])


if __name__ == "__main__":
    unittest.main()
