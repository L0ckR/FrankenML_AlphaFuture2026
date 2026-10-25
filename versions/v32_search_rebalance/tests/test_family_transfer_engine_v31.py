"""Transfer wiring contracts with real parser/graph and fake provider/workers.

No live requests, estimator fitting or dataset reads. The tests check that
proposal compilation grants neither a measured score nor publication rights.
"""
from __future__ import annotations

from contextlib import nullcontext
import copy
from dataclasses import replace
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock, Mock, patch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "tests")]
from frankenml_config import Config
from frankenml_engine import Engine
from frankenml_llm import Planner
from frankenml_llm_vocabulary import experiment_vocabulary
from frankenml_search import ExperimentGraph
from frankenml_skills import research_skills
from test_family_transfer import action, history


PROFILE = {"columns": ["measurement", "entity", "kind", "period"], "n_features": 4,
    "n_rows_train": 1000, "n_rows_test": 10, "task_type": "regression", "metric": "rmse"}


def response(body):
    return {"id": "synthetic-response", "model": "synthetic-model", "choices": [
        {"message": {"role": "assistant", "content": json.dumps(body)}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 30, "completion_tokens": 100, "total_tokens": 130}}


class FamilyTransferEngineTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        env = patch.dict(os.environ, {"OPENAI_API_KEY": "synthetic-key",
            "OPENAI_MODEL": "synthetic-model", "OPENAI_BASE_URL": "https://invalid.example/v1",
            "FRANKEN_LLM_MAX_CALLS": "12", "FRANKEN_LLM_MAX_TOKENS": "64000",
            "FRANKEN_LLM_CONTEXT_CHARS": "24000", "FRANKEN_LLM_TOOLKIT": "1"})
        env.start(); self.addCleanup(env.stop)

    def engine(self):
        e = Engine.__new__(Engine)
        e.config = Config(seconds=1000, max_trials=12, trial_seconds=100, threads=1,
            llm=True, llm_features=True, llm_loop="adaptive", refit=True)
        e.directory = self.root
        e.task = SimpleNamespace(task_type="regression", metric="rmse",
            task_metadata={}, profile=copy.deepcopy(PROFILE))
        e.records = history()
        e.research_results = []
        e.successes = []
        e.journal = Mock()
        e.graph = ExperimentGraph("regression", "rmse", "portfolio", 2026, llm_loop="adaptive")
        e.graph.drafts = []
        e.graph.expected_cost = Mock(return_value=10.)
        e.remaining = Mock(return_value=1000.)
        e._search_reserve = Mock(return_value=100.)
        e._review_wall_reserve = Mock(return_value=20.)
        e.reserve = Mock(return_value=50.)
        e.run_trial = Mock(side_effect=AssertionError("Compilation must not fit"))
        e._write = Mock(side_effect=AssertionError("Compilation must not publish"))
        return e

    def planner(self, *, calls=12):
        p = Planner({"task_type": "regression", "metric": "rmse",
            "research_contract": "verified_evidence_v1"}, self.root / "planner",
            time.monotonic() + 1000, enabled=True, loop="adaptive")
        p.max_calls = calls
        self.addCleanup(p.close_async)
        return p

    def test_compile_receipt_has_no_measurement_and_preserves_verified_representation(self):
        e = self.engine(); before = copy.deepcopy(e.records)
        compiled = e._compile_family_transfer_action(action())
        self.assertIsNotNone(compiled, e.research_results[-1])
        self.assertEqual(e.records, before)
        self.assertEqual(compiled["features"], e.records[0]["candidate"]["features"])
        self.assertEqual(compiled["parent_id"], "source")
        self.assertEqual(e.graph.enqueue([compiled]), 1)
        self.assertEqual(e.graph.external[0]["features"], compiled["features"])
        receipt = json.loads((self.root / "research_results.json").read_text())[-1]
        self.assertEqual(receipt["status"], "compiled")
        self.assertIsNone(receipt["score"])
        self.assertIsNone(receipt["utility"])
        self.assertFalse(receipt["new_training_performed"])
        self.assertFalse(receipt["transfer_proposal"]["publication_authorized"])
        self.assertTrue(receipt["transfer_proposal"]["requires_primary_and_secondary_validation"])
        e.run_trial.assert_not_called(); e._write.assert_not_called()

    def test_compile_rejects_budget_exhaustion_nonfinite_cost_and_closed_confirmation(self):
        for kind in ("per_trial", "time", "nan", "zero", "confirmed"):
            with self.subTest(kind=kind):
                e = self.engine()
                if kind == "per_trial": e.graph.expected_cost.return_value = 101.
                elif kind == "time": e.remaining.return_value = 118.
                elif kind == "nan": e.graph.expected_cost.return_value = float("nan")
                elif kind == "zero": e.graph.expected_cost.return_value = 0.
                else: e._supervised_confirmation_consumed = True
                self.assertIsNone(e._compile_family_transfer_action(action()))
                self.assertEqual(e.research_results[-1]["status"], "unavailable")
                self.assertIsNone(e.research_results[-1]["score"])
                self.assertFalse(e.graph.external)
                e.run_trial.assert_not_called(); e._write.assert_not_called()

    def test_compile_checks_actual_profile_and_generated_features_switch(self):
        e = self.engine()
        e.records[0]["candidate"]["features"] = {"selected_columns": ["does_not_exist"]}
        self.assertIsNone(e._compile_family_transfer_action(action()))
        self.assertIn("Unknown requested feature", e.research_results[-1]["error"])
        e = self.engine()
        code = "def transform(X):\n    return X.copy()\n"
        digest = hashlib.sha256(code.encode()).hexdigest()
        e.records[0]["candidate"].update(feature_code=code, feature_code_sha256=digest)
        e.records[0].update(feature_applied=True, feature_code_sha256=digest,
            feature_isolation={"filesystem_denied": True, "network_denied": True,
                "input_contains_labels": False})
        e.config = replace(e.config, llm_features=False)
        self.assertIsNone(e._compile_family_transfer_action(action()))
        self.assertIn("Generated features are disabled", e.research_results[-1]["error"])

    def test_changed_or_invalid_source_cannot_enter_queue_after_action_validation(self):
        from frankenml_transfer_tools import validate_family_transfer_action
        for change in ("code_hash", "training", "objective"):
            e = self.engine(); prepared = validate_family_transfer_action(action(), e.records, "regression")
            if change == "code_hash":
                e.records[0]["candidate"]["feature_code_sha256"] = "f" * 64
            elif change == "training": e.records[0]["training_completed"] = False
            else:
                e.records[0]["candidate"].update(family="lightgbm", params={"residual_loss": "fair"})
            with self.subTest(change=change):
                self.assertIsNone(e._compile_family_transfer_action(prepared))
                self.assertFalse(e.graph.external)

    def test_generated_source_needs_explicit_feature_isolation_attestation(self):
        valid = {"filesystem_denied": True, "network_denied": True,
            "input_contains_labels": False}
        variants = [None, {}, {"filesystem_denied": True, "network_denied": True},
            {**valid, "filesystem_denied": False}, {**valid, "network_denied": False},
            {**valid, "input_contains_labels": True}, {**valid, "input_contains_labels": None}]
        for evidence in variants + [valid]:
            with self.subTest(evidence=evidence):
                e = self.engine()
                code = "def transform(X):\n    return X.copy()\n"
                digest = hashlib.sha256(code.encode()).hexdigest()
                e.records[0]["candidate"].update(feature_code=code, feature_code_sha256=digest)
                e.records[0].update(feature_applied=True, feature_code_sha256=digest)
                if evidence is not None:
                    e.records[0]["feature_isolation"] = evidence
                candidate = e._compile_family_transfer_action(action())
                if evidence == valid:
                    self.assertIsNotNone(candidate, e.research_results[-1])
                    self.assertEqual(candidate["feature_code_sha256"], digest)
                else:
                    self.assertIsNone(candidate, "Unattested generated source must not transfer")
                    self.assertEqual(e.research_results[-1]["status"], "unavailable")
                e.run_trial.assert_not_called(); e._write.assert_not_called()

    def test_raw_tool_audit_is_replaced_by_real_planner_evidence_check(self):
        p = self.planner(); rows = history()
        forged = action(evidence_audit={"passed": True, "forged": True})
        with patch.object(Planner, "_sdk_chat", new_callable=AsyncMock) as transport:
            transport.return_value = response({"research_actions": [forged]})
            self.assertEqual(p.propose(PROFILE, rows, rows, 100.), [])
        self.assertEqual(len(p.pending_research_actions), 1, p.candidate_rejections_by_reason)
        verified = p.pending_research_actions[0]["evidence_audit"]
        self.assertTrue(verified["passed"])
        self.assertNotIn("forged", verified)
        self.assertTrue(verified["request_sha256"])
        e = self.engine()
        candidate = e._compile_family_transfer_action(p.pending_research_actions[0])
        self.assertIsNotNone(candidate, e.research_results[-1])
        self.assertEqual(candidate["evidence_audit"], verified)

    def test_planner_rejects_false_or_absent_required_evidence(self):
        for claims in ([], [{"fact_id": "source:score", "value": -999.}],
                       [{"fact_id": "invisible:score", "value": 40.}]):
            with self.subTest(claims=claims):
                p = self.planner(); rows = history()
                with patch.object(Planner, "_sdk_chat", new_callable=AsyncMock) as transport:
                    transport.return_value = response({"research_actions": [action(evidence_claims=claims)]})
                    p.propose(PROFILE, rows, rows, 100.)
                self.assertEqual(p.pending_research_actions, [])
                self.assertEqual(p.candidate_rejections_by_reason.get("research_action_schema"), 1)

    def test_planner_rejects_tool_without_feedback_and_final_review_budget(self):
        p = self.planner(calls=3); p.calls = 1; rows = history()
        with patch.object(Planner, "_sdk_chat", new_callable=AsyncMock) as transport:
            transport.return_value = response({"research_actions": [action()]})
            p.propose(PROFILE, rows, rows, 100.)
        self.assertFalse(p.pending_research_actions)
        self.assertEqual(p.candidate_rejections_by_reason.get("research_followup_budget"), 1)
        self.assertTrue(p._can_call("review"))

    def test_real_ask_routes_prepared_action_into_ordinary_graph_without_fit(self):
        e = self.engine(); e.planner = self.planner()
        for index in range(2):
            row = copy.deepcopy(e.records[0]); row["trial_id"] = "other" + str(index)
            row["score"] += index + 1.; row["candidate"]["params"]["depth"] = 4 + index
            e.records.append(row)
        for row in e.records:
            row.update(origin="builtin", utility=-row["score"], elapsed_seconds=2.)
            e.graph.observe(row)
        e._release_unaffordable_coding_phase = Mock()
        e._llm_allowance = Mock(return_value=100.)
        e._preserve_llm_calls = lambda _: nullcontext()
        e._coding_phase_attempted = True
        e._supervised_guard_enabled = False
        e._planning_rounds = e._proposals_enqueued = e._planning_skipped_pending = 0
        with patch.object(Planner, "_sdk_chat", new_callable=AsyncMock) as transport:
            transport.return_value = response({"research_actions": [action()]})
            self.assertTrue(e._ask(idle=True), e.journal.emit.call_args_list)
        self.assertEqual(e._proposals_enqueued, 1)
        self.assertEqual(len(e.graph.external), 1)
        candidate = e.graph.external[0]
        self.assertEqual(candidate["parent_id"], "source")
        self.assertEqual(candidate["features"], e.records[0]["candidate"]["features"])
        self.assertEqual(candidate["family_transfer"]["source_trial_id"], "source")
        self.assertTrue(candidate["evidence_audit"]["passed"])
        self.assertEqual(len(e.records), 3)
        e.run_trial.assert_not_called(); e._write.assert_not_called()

    def test_enqueue_cannot_silently_strip_explicit_transfer_representation(self):
        e = self.engine()
        e.records[0]["candidate"]["features"] = {"missing_count": True}
        e.graph.set_feature_profile({"scope": "training_inputs_only", "rows": 100,
            "columns": ["measurement"], "missing_count_informative": False})
        candidate = e._compile_family_transfer_action(action())
        # Compilation may explicitly refuse an unsupported exact transfer, but
        # a successful compilation must not change its representation in queue.
        if candidate is None:
            self.assertEqual(e.research_results[-1]["status"], "unavailable")
            return
        self.assertEqual(e.graph.enqueue([candidate]), 1)
        self.assertEqual(e.graph.external[0]["features"], e.records[0]["candidate"]["features"])

    def test_tool_visible_only_when_enabled_and_supervised_card(self):
        self.assertIn("propose_family_transfer", experiment_vocabulary()["research_tools"])
        with patch.dict(os.environ, {"FRANKEN_LLM_TOOLKIT": "0"}):
            self.assertNotIn("propose_family_transfer", experiment_vocabulary()["research_tools"])


if __name__ == "__main__":
    unittest.main()
