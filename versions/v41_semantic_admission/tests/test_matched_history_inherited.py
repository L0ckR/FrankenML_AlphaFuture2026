"""No-fit search contracts. No data files, provider calls or quality claims."""
from pathlib import Path
import copy
import json
import sys
import unittest
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import numpy as np
import pandas as pd
from frankenml_hypotheses import temporal_history_hypotheses, materialize_history_template
from frankenml_search import ExperimentGraph, recipe_lineage, sanitize


def make_graph():
    graph = ExperimentGraph("regression", "rmse", "portfolio", 20261028, "adaptive")
    task = SimpleNamespace(task_type="regression", metric="rmse", X=pd.DataFrame({
        "period": np.repeat([1, 2, 3], 80), "entity": np.tile(np.arange(80), 3),
        "kind": np.tile(np.where(np.arange(80) % 2, "x", "y"), 3),
        "attribute": np.tile(np.arange(80) * 1.1, 3)}))
    recipes, evidence = temporal_history_hypotheses(task, {"kind": "temporal_holdout", "details": {"column": "period"}}, graph.drafts)
    assert evidence["eligible"] and len(recipes) == 7
    graph.drafts[3:3] = recipes
    return graph


def record(graph, index, utility, **overrides):
    row = {"trial_id": "t%03d" % index, "candidate": copy.deepcopy(graph.drafts[index]),
           "status": "ok", "score": -utility, "utility": utility, "origin": "builtin",
           "worker_started": True, "training_started": True, "training_completed": True,
           "execution": {"status": "ok", "returncode": 0}, "metadata": {},
           "best_iteration": 5, "elapsed_seconds": .1}
    row.update(overrides)
    return row


def finish(graph, records=None):
    rows = records or [record(graph, 0, -41.), record(graph, 1, -40.), record(graph, 2, -32.)]
    for row in rows:
        graph.observe(row)
    return rows


def children(graph):
    return [row for row in graph.drafts if row.get("history_parent_binding", {}).get("status") == "materialized"]


class MatchedHistoryTests(unittest.TestCase):
    def test_after_three_before_next_or_planner(self):
        g = make_graph(); original = copy.deepcopy(g.drafts)
        rows = [record(g, i, [-41., -40., -32.][i]) for i in range(3)]
        for row in rows[:2]: g.observe(row)
        self.assertEqual(g.drafts, original)
        self.assertIsNone(g.expansion_summary()["history_parent_binding"])
        g.observe(rows[2])
        self.assertEqual(len(children(g)), 7)
        self.assertEqual(g.drafts[:3], original[:3])
        self.assertEqual(len(g.drafts), len(original))
        self.assertEqual(len(g.remaining_builtin_recipes()), len(original)-3)
        for child in children(g):
            self.assertEqual(child["parent_id"], "t002" if child["family"] == "lightgbm" else "t001")
            self.assertEqual(child["origin"], "builtin")

    def test_exact_recipe_inheritance_and_explicit_fair_delta(self):
        g = make_graph(); rows = [record(g, i, [-41., -40., -32.][i]) for i in range(3)]
        rows[2]["candidate"]["features"] = {"missing_count": True, "frequency": True}
        rows[2]["candidate"]["params"]["reg_alpha"] = .7
        finish(g, rows)
        for child in children(g):
            p = rows[int(child["parent_id"][1:])]["candidate"]
            expected_params = copy.deepcopy(p["params"])
            if child["changed_component"] == "historical_residual_loss": expected_params["residual_loss"] = "fair"
            self.assertEqual(child["params"], expected_params)
            self.assertEqual({k:v for k,v in child["features"].items() if k != "temporal_history"}, p["features"])
            self.assertEqual(child["target_transform"], p["target_transform"])
            self.assertNotEqual(child["params"].get("n_estimators"), rows[2]["best_iteration"])
        receipts = g.expansion_summary()["history_parent_binding"]["rows"]
        self.assertTrue(all(r["effective_parent_diff"]["semantic_change"] for r in receipts))
        self.assertTrue(all(all(c["path"].startswith("features.temporal_history") or c["path"] == "params.residual_loss"
                               for c in r["effective_parent_diff"]["changes"]) for r in receipts))

    def test_later_better_or_secondary_evidence_never_rebinds(self):
        g = make_graph(); rows = finish(g)
        before, receipt = copy.deepcopy(g.drafts), copy.deepcopy(g.expansion_summary()["history_parent_binding"])
        row = copy.deepcopy(rows[2]); row.update(trial_id="later", utility=999.)
        row["candidate"]["params"]["num_leaves"] = 200
        g.observe(row)
        g.records[0]["secondary_utility"] = 999999.
        g._materialize_history_parents()
        self.assertEqual(g.drafts, before)
        self.assertEqual(g.expansion_summary()["history_parent_binding"], receipt)

    def test_incomplete_invalid_or_nonfinite_cannot_win(self):
        for bad in ({"status":"error"}, {"training_completed":False}, {"worker_started":False},
                    {"execution":{"status":"timeout","returncode":-9}}, {"utility":float("nan")},
                    {"utility":True}, {"metadata":{"fit_capacity_complete":False}},
                    {"metadata":{"nested":{"stop_reason":"deadline"}}}, {"purpose":"hypothesis_screening"},
                    {"purpose":"secondary_validation"}, {"purpose":"full_refit"}, {"purpose":"unknown"},
                    {"metadata":{"outer_labels_used_for_fit":True}}):
            with self.subTest(bad=bad):
                g = make_graph(); rows = [record(g, i, [-41.,-40.,-32.][i]) for i in range(3)]
                rows[2].update(bad); finish(g, rows)
                self.assertTrue(all(c["parent_id"] == "t000" for c in children(g) if c["family"] == "lightgbm"))

    def test_no_family_parent_omits_only_that_family_templates(self):
        g = make_graph(); original = copy.deepcopy(g.drafts)
        rows = [record(g, i, [-41.,-40.,-32.][i]) for i in range(3)]
        rows[1]["status"] = "error"; finish(g, rows)
        self.assertEqual(len(children(g)), 4)
        self.assertTrue(all(c["family"] == "lightgbm" for c in children(g)))
        self.assertEqual(g.drafts[:3], original[:3])
        self.assertEqual(g.drafts[-len(original[10:]):], original[10:])
        reasons = [r.get("reason") for r in g.expansion_summary()["history_parent_binding"]["rows"]]
        self.assertEqual(reasons.count("no_completed_compatible_bootstrap_parent"), 3)

    def test_log_parent_kept_for_feature_only_raw_parent_for_residual(self):
        g = make_graph(); rows = [record(g,i,[-41.,-40.,-32.][i]) for i in range(3)]
        rows[2]["candidate"]["target_transform"] = "log1p"; finish(g, rows)
        for child in children(g):
            if child["family"] != "lightgbm": continue
            residual = child["features"]["temporal_history"].get("residual_baseline")
            self.assertEqual(child["parent_id"], "t000" if residual else "t002")
            self.assertEqual(child["target_transform"], "none" if residual else "log1p")

    def test_no_raw_parent_omits_residual_and_helper_rejects_conversion(self):
        g=make_graph(); rows=[record(g,i,[-41.,-40.,-32.][i]) for i in range(3)]
        template=next(c for c in g.drafts if c.get("changed_component")=="historical_residual")
        for r in rows: r["candidate"]["target_transform"]="log1p"
        with self.assertRaises(ValueError): materialize_history_template(template, rows[0])
        finish(g, rows)
        self.assertEqual(len(children(g)),4)
        self.assertTrue(all(c["target_transform"]=="log1p" for c in children(g)))

    def test_seen_template_and_sets_are_preserved(self):
        g=make_graph(); template=g.drafts[3]; g.mark_seen(template)
        original=copy.deepcopy(template); raw_before=set(g.seen); semantic_before=set(g._semantic_seen)
        rows=finish(g)
        self.assertIn(original,g.drafts)
        self.assertTrue(raw_before.issubset(g.seen)); self.assertTrue(semantic_before.issubset(g._semantic_seen))
        self.assertEqual(g.records,rows)
        self.assertEqual(len(children(g)),6)

    def test_accepted_llm_semantic_duplicate_preserved_not_relabelled(self):
        g=make_graph(); rows=[record(g,i,[-41.,-40.,-32.][i]) for i in range(3)]
        template=next(c for c in g.drafts if c.get("changed_component")=="historical_residual" and c["family"]=="lightgbm")
        proposal=sanitize(materialize_history_template(template, rows[2]))
        proposal.update(origin="llm", proposal_provenance={"real_call":"call-1"})
        proposal.pop("history_parent_binding")
        g.external=[proposal]; before=copy.deepcopy(g.external); finish(g,rows)
        self.assertEqual(g.external,before)
        self.assertFalse(any(g.semantic_fingerprint(c)==g.semantic_fingerprint(proposal) for c in children(g)))
        self.assertIn("accepted_external_recipe",[r.get("reason") for r in g.expansion_summary()["history_parent_binding"]["rows"]])

    def test_already_seen_rebased_identity_not_rerun(self):
        g=make_graph(); rows=[record(g,i,[-41.,-40.,-32.][i]) for i in range(3)]
        candidate=sanitize(materialize_history_template(g.drafts[3],rows[2])); g.mark_seen(candidate)
        finish(g,rows)
        self.assertNotIn(g.semantic_fingerprint(candidate),[g.semantic_fingerprint(c) for c in children(g)])

    def test_unmarked_history_and_other_drafts_unchanged(self):
        g=make_graph(); custom=copy.deepcopy(g.drafts[3]); custom.pop("history_parent_binding")
        custom["features"]["temporal_history"]["smoothing"]=17.; custom["origin"]="llm"
        g.drafts.append(custom); original=copy.deepcopy(custom); finish(g)
        self.assertEqual(g.drafts[-1],original)

    def test_tie_uses_first_observed_and_no_extra_portfolio(self):
        g=make_graph(); count=len(g.drafts)
        finish(g,[record(g,i,[-32.,-40.,-32.][i]) for i in range(3)])
        self.assertEqual(len(g.drafts),count)
        self.assertTrue(all(c["parent_id"]=="t000" for c in children(g) if c["family"]=="lightgbm"))

    def test_parent_provenance_or_generated_source_not_inherited(self):
        for key,value in (("origin","llm"),("parent_id","older"),("feature_code","def f(x): return x"),
                          ("feature_request","new input"),("proposal_provenance",{"call":"real"}),
                          ("reference_ids",["unresolved"])):
            with self.subTest(key=key):
                g=make_graph(); rows=[record(g,i,[-41.,-40.,-32.][i]) for i in range(3)]
                rows[2]["candidate"][key]=value; finish(g,rows)
                self.assertTrue(all(c["parent_id"]=="t000" for c in children(g) if c["family"]=="lightgbm"))
                self.assertTrue(all("proposal_provenance" not in c and "evidence_claims" not in c for c in children(g)))

    def test_valid_builtin_ancestry_and_anchor_identity_set_not_mutated(self):
        g=make_graph(); initial={g.semantic_fingerprint(c) for c in g.drafts}; saved=set(initial)
        rows=finish(g)
        for child in children(g):
            row={"trial_id":"new", "candidate":child, "origin":"builtin"}
            lineage=recipe_lineage(row,rows+[row])
            self.assertEqual(lineage["origins"],["builtin"])
            self.assertTrue(child["parent_id"])
        self.assertEqual(initial,saved)
        self.assertTrue(any(g.semantic_fingerprint(c) not in initial for c in children(g) if c["family"]=="lightgbm"))

    def test_classification_no_history_no_behavior_change(self):
        g=ExperimentGraph("classification","macro_f1","portfolio",1,"adaptive")
        original=copy.deepcopy(g.drafts)
        finish(g)
        self.assertEqual(g.drafts,original)
        self.assertEqual(g.expansion_summary()["history_parent_binding"]["rows"],[])


if __name__=="__main__": unittest.main(verbosity=2)
