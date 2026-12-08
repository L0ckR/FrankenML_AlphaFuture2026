"""Pure metadata and source tests; no Planner/Engine/API/data loading."""
import ast
import copy
import importlib.util
from pathlib import Path
import unittest

BASE = Path(__file__).resolve().parents[1]
ROOT = BASE.parents[1]
spec = importlib.util.spec_from_file_location('_component', BASE/'scripts/prepare_component_validation.py')
helper = importlib.util.module_from_spec(spec); spec.loader.exec_module(helper)


class ComponentHelpers(unittest.TestCase):
    def test_actual_noaction_outcome_is_retained(self):
        p = helper.read(BASE/'validation/bounded_call_plan_001.json')
        summary = helper.read(Path(p['outputs']['proposals'])/'summary.json')
        review = helper.read(BASE/'validation/independent_noaction_live_review_001.json')
        helper.require_original_outcome(summary, review)
        self.assertFalse(summary['both_trainable'])

    def test_latest_selection_uses_completion_not_best_score(self):
        p = helper.read(BASE/'validation/bounded_call_plan_001.json')
        case = helper.read(Path(p['outputs']['proposals'])/'decision_01/classification_citation_failure_context/case_context.json')
        latest, finished = helper.latest_historical(case)
        self.assertEqual(latest['trial_id'], 't012_dd676002')
        self.assertEqual(latest['candidate']['proposal_provenance']['call'], 9)
        self.assertLess(finished, case['source']['captured_time'])
        better = next(r for r in case['history'] if r['trial_id']=='t010_16b872fc')
        self.assertLess(latest['score'], better['score'])

    def test_original_admitted_class_recipe_exact_export(self):
        p = helper.read(BASE/'validation/bounded_call_plan_001.json')
        case = helper.read(Path(p['outputs']['proposals'])/'decision_01/classification_citation_failure_context/case_context.json')
        latest, _ = helper.latest_historical(case)
        recorded = copy.deepcopy(helper.recorded_planner_candidate(case, latest))
        self.assertIn('effective_config', recorded)
        recorded.pop('effective_config')
        self.assertEqual(recorded, latest['candidate'])

    def test_component_provenance_does_not_claim_fresh_classification(self):
        sources = {'regression': {'mode':'fresh_current_revision_decision','original_candidate_archive':{'sha256':'current'},'receipt':{'sha256':'r'}},
                   'classification': {'mode':'recorded_prior_revision_response_replay','original_candidate_archive':{'sha256':'prior'},'historical_trial_id':'t012','historical_call':9}}
        p = helper.component_provenance(sources)
        self.assertTrue(p['regression']['fresh_current_proposal'])
        self.assertFalse(p['classification']['fresh_current_proposal'])
        sources['classification']['mode'] = 'fresh_current_revision_decision'
        with self.assertRaises(AssertionError): helper.component_provenance(sources)

    def test_original_noaction_false_rejected(self):
        p = helper.read(BASE/'validation/bounded_call_plan_001.json')
        summary = helper.read(Path(p['outputs']['proposals'])/'summary.json')
        review = helper.read(BASE/'validation/independent_noaction_live_review_001.json')
        review['actor_retired'] = False
        with self.assertRaises(AssertionError): helper.require_original_outcome(summary, review)

    def test_worker_fit_refit_body_is_exactly_reused(self):
        old = (ROOT/'versions/v41_rev17_empty_decision_wire/scripts/validate_component_execution_v2.py').read_text().replace('v41_rev17','v41_rev18')
        new = (BASE/'scripts/validate_component_execution.py').read_text()
        def loop(source):
            tree = ast.parse(source)
            return next(n for n in ast.walk(tree) if isinstance(n,ast.For) and ast.unparse(n.target)=='fixture' and ast.unparse(n.iter)=='fixtures' and any(isinstance(x,ast.With) for x in ast.walk(n)))
        self.assertEqual(ast.dump(loop(old)), ast.dump(loop(new)))

    def test_offline_registration_precedes_model_import(self):
        tree = ast.parse((BASE/'scripts/prepare_component_validation.py').read_text())
        method = next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='offline_admission')
        writes = [n.lineno for n in ast.walk(method) if isinstance(n,ast.Call) and isinstance(n.func,ast.Name) and n.func.id=='write' and 'started.json' in ast.unparse(n)]
        imports = [n.lineno for n in ast.walk(method) if isinstance(n,ast.Import) and any(a.name=='frankenml_llm' for a in n.names)]
        self.assertEqual(len(writes), 1); self.assertLess(writes[0], imports[0])

    def test_feedback_uses_two_first_calls_no_extra_proposal(self):
        source = (BASE/'scripts/prepare_component_validation.py').read_text(); tree=ast.parse(source)
        method=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='feedback')
        self.assertFalse(any(isinstance(n,ast.While) for n in ast.walk(method)))
        calls=[n for n in ast.walk(method) if isinstance(n,ast.Call) and ast.unparse(n.func)=='recorder.one']
        self.assertEqual(len(calls),1)
        self.assertIn("result['cumulative_live_calls'] <= 4", source)


if __name__=='__main__': unittest.main()
