"""Finite policy, grouped fit-only decision rule, tiny CPU1 integration."""
import copy
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
import research as m


class StudyPolicyTests(unittest.TestCase):
    def test_finite_plan_neural_ceiling_and_objective_diversity(self):
        plan = m.study_design()
        self.assertEqual(len(plan["anchors"]), 6)
        self.assertEqual(len(plan["hpo_slots"]), 10)
        self.assertNotIn("tabm", {r["family"] for r in plan["anchors"]})
        self.assertEqual({r["params"]["objective"] for r in plan["anchors"] if r["family"] == "lightgbm"},
                         {"multiclass", "multiclassova"})
        self.assertLessEqual(plan["neural_stage"]["aggregate_seconds_including_refit"], .1 * plan["seconds"])
        total = (len(plan["anchors"]) * plan["anchor_max_seconds"]
            + len(plan["hpo_slots"]) * plan["hpo_max_seconds"] + plan["bias_stage"]["max_seconds"]
            + plan["neural_stage"]["max_seconds"] + plan["selection_and_integrity_seconds"]
            + plan["refit_confirmation_reserve_seconds"] + plan["unallocated_guard_seconds"])
        self.assertEqual(total, plan["seconds"])
        self.assertFalse(plan["resource_matched_to_cpu_agent"])

    def test_hpo_studies_keep_explicit_objective_and_valid_parameter_names(self):
        import optuna
        for family in ("lightgbm", "lightgbm_ova", "catboost", "xgboost"):
            study = optuna.create_study(sampler=optuna.samplers.RandomSampler(seed=32))
            recipe = m.suggest_candidate(study.ask(), family, seed=32)
            self.assertFalse(set(recipe["params"]) - m.PARAMETERS[recipe["family"]])
            self.assertLessEqual(recipe["class_weight_power"], 1.)
            if family.startswith("lightgbm"):
                self.assertEqual(recipe["params"]["objective"], "multiclassova" if family.endswith("ova") else "multiclass")
        with self.assertRaisesRegex(ValueError, "Unsupported"):
            m.suggest_candidate(None, "tabm")

    def test_fixed_tree_neural_probe_retains_control_and_never_retunes_tree(self):
        y = np.array([0, 1, 2, 0, 1, 2])
        tree = np.eye(3)[y] * .5 + 1/6
        bad = np.roll(tree, 1, axis=1)
        result = m.fixed_tree_tabm_probe(tree, bad, y)
        self.assertEqual(result["selected_tabm_weight"], 0.)
        self.assertFalse(result["tree_recipe_reoptimized"])
        self.assertEqual({r["tabm_weight"] for r in result["rows"]}, {0., .05, .10, .20})
        self.assertEqual(len({r["tree_prediction_sha256"] for r in result["rows"]}), 1)

    def test_whole_tree_mixture_can_use_individually_weaker_member(self):
        y = np.array([0, 0, 1, 1])
        a = np.array([[.9,.1],[.4,.6],[.1,.9],[.1,.9]])
        b = np.array([[.49,.51],[.99,.01],[.51,.49],[.01,.99]])
        records = {"a": {"recipe": {"family":"lightgbm"}, "valid":a},
                   "b": {"recipe": {"family":"catboost"}, "valid":b}}
        self.assertLess(m.macro_f1(y,b),m.macro_f1(y,a))
        decision = m.select_tree_blend(records,y)
        self.assertGreater(decision["score"],m.macro_f1(y,a))
        self.assertGreater(decision["weights"].get("b",0),0)


class GroupedBiasTests(unittest.TestCase):
    def setUp(self):
        # Duplicates share predictor vectors. No dataset-specific feature names.
        self.X = pd.DataFrame({"x":np.repeat(np.arange(150),2),"c":np.repeat(np.arange(150)%5,2).astype(str)})
        self.y = np.repeat(np.arange(150)%3,2)
        self.stop = pd.DataFrame({"x":np.arange(1000,1030),"c":["unseen"]*30})
        self.query = pd.DataFrame({"x":np.arange(2000,2020),"c":["unseen"]*20})
        self.base = m.initial_candidates()[0]
        self.base["params"].update(n_estimators=4,num_leaves=7,min_child_samples=3)
        self.base["patience"] = 2
        self.recipe = m.bias_candidate(self.base)

    def test_nested_oof_separates_fit_stop_and_held_groups_and_covers_once(self):
        splits, groups = m.grouped_oof_splits(self.X,self.y,n_classes=3,seed=17)
        cover=np.zeros(len(self.X),dtype=int)
        for row in splits:
            for left,right in (("fit","stop"),("fit","held"),("stop","held")):
                self.assertFalse(set(groups[row[left]]) & set(groups[row[right]]))
            cover[row["held"]] += 1
        np.testing.assert_array_equal(cover,np.ones(len(self.X)))

    def test_bias_depends_only_on_nested_fit_oof_labels_not_external_stop(self):
        calls=[]
        def fake(X_fit,y_fit,X_stop,y_stop,X_query,**kwargs):
            calls.append((X_fit.copy(),X_stop.copy(),X_query.copy(),kwargs))
            p=lambda X: .8*np.eye(3)[(X["x"].to_numpy()%3).astype(int)]+.2/3
            return {"valid_pred":p(X_stop) if X_stop is not None else None,"test_pred":p(X_query),
                    "best_iteration":4,"metadata":{"wall_seconds":.01,"ignored_params":[]}}
        with patch.object(m,"_fit_base_predict",side_effect=fake):
            first=m.fit_predict(self.X,self.y,self.stop,np.arange(30)%3,self.query,
                recipe=self.recipe,n_classes=3,seed=17,threads=1,max_seconds=10.)
            second=m.fit_predict(self.X,self.y,self.stop,(np.arange(30)+1)%3,self.query,
                recipe=self.recipe,n_classes=3,seed=17,threads=1,max_seconds=10.)
        self.assertEqual(first["metadata"]["locked_decision_bias"],second["metadata"]["locked_decision_bias"])
        self.assertEqual(len(calls),8)
        for call in calls[:3]+calls[4:7]:
            self.assertLess(call[0]["x"].max(),1000)
            self.assertLess(call[1]["x"].max(),1000)
            self.assertLess(call[2]["x"].max(),1000)
            self.assertFalse(set(call[0]["x"]) & set(call[2]["x"]))
            self.assertFalse(set(call[1]["x"]) & set(call[2]["x"]))

    def test_real_tiny_cpu_oof_fit_and_locked_refit(self):
        result=m.fit_predict(self.X,self.y,self.stop,np.arange(30)%3,self.query,
            recipe=self.recipe,n_classes=3,seed=17,threads=1,max_seconds=20.)
        self.assertTrue(result["metadata"]["oof_training_performed"])
        self.assertEqual(len(result["metadata"]["oof_folds"]),3)
        final=copy.deepcopy(self.recipe)
        final["locked_decision_bias"]=result["metadata"]["locked_decision_bias"]
        final["params"]["best_iteration"]=result["best_iteration"]
        with patch.object(m,"grouped_oof_splits",side_effect=AssertionError("refit must not recalibrate")):
            refit=m.fit_predict(self.X,self.y,None,None,self.query,recipe=final,n_classes=3,
                seed=17,threads=1,max_seconds=20.,refit=True)
        self.assertFalse(refit["metadata"]["oof_training_performed"])
        self.assertIsNone(refit["valid_pred"])
        self.assertEqual(refit["best_iteration"],result["best_iteration"])
        np.testing.assert_allclose(refit["test_pred"].sum(1),1.)
        bad=copy.deepcopy(final);bad["locked_decision_bias"]["log_bias"][0]=4.
        with self.assertRaisesRegex(ValueError,"hash mismatch"):
            m.fit_predict(self.X,self.y,None,None,self.query,recipe=bad,n_classes=3,
                seed=17,threads=1,max_seconds=20.,refit=True)
        bad=copy.deepcopy(final);bad["base_recipe"]["class_weight_power"]=.123
        with self.assertRaisesRegex(ValueError,"mismatched"):
            m.fit_predict(self.X,self.y,None,None,self.query,recipe=bad,n_classes=3,
                seed=17,threads=1,max_seconds=20.,refit=True)

    def test_cannot_inject_valid_selected_rounds_or_incomplete_rare_folds(self):
        self.recipe["base_recipe"]["params"]["best_iteration"]=4
        with patch.object(m,"_fit_base_predict") as fit:
            with self.assertRaisesRegex(ValueError,"validation-selected"):
                m.fit_predict(self.X,self.y,self.stop,np.arange(30)%3,self.query,
                    recipe=self.recipe,n_classes=3,seed=17,threads=1,max_seconds=10.)
            fit.assert_not_called()
        y=np.zeros(len(self.y),dtype=int);y[-2:]=1
        with self.assertRaisesRegex(ValueError,"lacks a class"):
            m.grouped_oof_splits(self.X,y,n_classes=2,seed=17)


if __name__ == "__main__":
    unittest.main()
