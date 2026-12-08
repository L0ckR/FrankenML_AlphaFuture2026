"""Pure metadata/source checks. No model construction, API or fit."""
from pathlib import Path
import ast, copy, importlib.util, json, unittest
HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('_component_under_test', HERE / 'prepare_component_validation_v2.py')
m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)

class ComponentValidationTests(unittest.TestCase):
    def setUp(self):
        root = HERE.parent / 'validation'
        self.summary = m.read(root / 'bounded_repair_001/live_feature_contract_001/summary.json')
        self.review = m.read(root / 'independent_noaction_live_review_001.json')
    def test_actual_original_outcome_is_not_trainable(self):
        m.require_original_outcome(self.summary, self.review)
    def test_original_noaction_cannot_be_relabelled(self):
        changed = copy.deepcopy(self.summary); changed['status'] = 'PASS'
        with self.assertRaises(AssertionError): m.require_original_outcome(changed, self.review)
    def test_no_extra_call_allowed_in_original(self):
        changed = copy.deepcopy(self.summary); changed['actual_live_calls'] = 3
        with self.assertRaises(AssertionError): m.require_original_outcome(changed, self.review)
    def test_both_trainable_cannot_be_fabricated(self):
        changed = copy.deepcopy(self.summary); changed['both_trainable'] = True
        with self.assertRaises(AssertionError): m.require_original_outcome(changed, self.review)
    def test_retirement_required(self):
        changed = copy.deepcopy(self.review); changed['process_retirement']['all_actors_retired'] = False
        with self.assertRaises(AssertionError): m.require_original_outcome(self.summary, changed)
    def test_exact_source_pair_provenance(self):
        old = m.source_records(m.OLD_REG, m.OLD_REG_ARCHIVE, 'recorded_prior_revision_response_replay')
        fresh = m.source_records(HERE.parent / 'validation/bounded_repair_001/live_feature_contract_001/decision_01/classification_late_planner_context',
            m.ROOT / 'submissions/frankenml_solution_v41_rev17_empty_decision_wire_candidate_flat.zip', 'fresh_current_revision_decision')
        self.assertNotEqual(old['original_candidate_archive'], fresh['original_candidate_archive'])
        self.assertEqual(m.read(m.checked(fresh['receipt']))['accepted'][0]['class_weight_power'], .85)
    def test_provenance_rejects_fresh_regression_label(self):
        sources = {'regression': {'mode': 'fresh_current_revision_decision'},
                   'classification': {'mode': 'fresh_current_revision_decision'}}
        with self.assertRaises(AssertionError): m.component_provenance(sources)
    def test_provenance_rejects_extra_task(self):
        with self.assertRaises(AssertionError): m.component_provenance({'regression': {}, 'classification': {}, 'other': {}})
    def test_helper_has_no_native_client(self):
        source = (HERE / 'prepare_component_validation_v2.py').read_text()
        self.assertNotIn('OpenAI(', source); self.assertNotIn('subprocess', source)
        self.assertEqual(source.count('recorder.one(env, case, out)'), 1)
        self.assertIn("for task in ('regression', 'classification')", source)
    def test_worker_core_unchanged(self):
        before = (HERE / 'validate_execution.py').read_text()
        after = (HERE / 'validate_component_execution_v2.py').read_text()
        funcs = ['worker_limits', 'retire', 'prepare_inputs']
        def trees(source): return {x.name: ast.dump(x, include_attributes=False) for x in ast.parse(source).body if isinstance(x, ast.FunctionDef)}
        a,b=trees(before),trees(after)
        for name in funcs: self.assertEqual(a[name], b[name], name)
        start="            request = {'work_dir': str(case)"; end="            if name.endswith('_primary'):"
        old=before[before.index(start):before.index(end)]
        new=after[after.index(start):after.index(end)]
        old=old.replace('Fresh candidate rejected by unchanged execution preflight; no fit claimed', 'Component candidate rejected by unchanged execution preflight; no fit claimed')
        self.assertEqual(old,new)
    def test_refit_capacity_unchanged(self):
        before=(HERE / 'validate_execution.py').read_text(); after=(HERE / 'validate_component_execution_v2.py').read_text()
        start='            if full:\n                primary = next'; end="            request = {'work_dir': str(case)"
        self.assertEqual(before[before.index(start):before.index(end)],after[after.index(start):after.index(end)])

if __name__ == '__main__': unittest.main()
