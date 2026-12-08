"""Pure metadata/receipt tests. No model constructors, API, TRAIN data or fits."""
import ast
import copy
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

BASE = Path(__file__).resolve().parents[1]
ROOT = BASE.parents[1]


def load(name):
    spec = importlib.util.spec_from_file_location(name, BASE / 'scripts' / (name + '.py'))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


probe = load('probe_citation_scope')
classifier = load('feedback_receipt')


def candidate_row():
    return dict(production_request_outcome='ok', actual_live_calls=1, sdk_delegate_invocations=1,
                terminal_admission_failure=None, raw_rejections=0, max_batch_obeyed=True,
                parent_capabilities_source_bound=True, citations_bound=True,
                no_pending_duplicates=True, no_measured_duplicates=True,
                production_admission_passed=True, accepted=[{'family': 'lightgbm'}],
                actions=[], valid_stop=False, passed=True)


class BoundedHelpers(unittest.TestCase):
    def test_actual_authorization_schema(self):
        value = probe.verify_authorization(probe.pin(BASE / 'validation/user_workflow_authorization_001.json'))
        self.assertEqual(value['bounded_phase']['maximum_live_calls'], 4)

    def test_actual_current_host_runtime_schema(self):
        result = probe.verify_host_and_runtime(
            probe.pin(BASE / 'validation/independent_prevalidation_host_identity_review_001.json'),
            probe.pin(BASE / 'validation/fresh_runtime_verification_001.json'))
        self.assertEqual(result, probe.EXPECTED_HOST)

    def test_actual_retirement_schema(self):
        value = probe.verify_previous_cancellation(
            probe.pin(probe.PRIOR / 'independent_cancellation_identity_verified_001.json'),
            probe.pin(probe.PRIOR / 'comparison_three_hour/comparison_plan.json'))
        self.assertEqual(value['total_checked'], 88)

    def test_authorization_rejects_changed_deadline(self):
        value = probe.read(BASE / 'validation/user_workflow_authorization_001.json')
        value['bounded_phase']['fixed_deadline_utc'] = '2026-10-27T00:53:43.616599+00:00'
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'value.json'; probe.write(path, value)
            with self.assertRaises(AssertionError): probe.verify_authorization(probe.pin(path))

    def test_runtime_rejects_wrong_host(self):
        value = probe.read(BASE / 'validation/fresh_runtime_verification_001.json')
        value['current_host']['boot_id'] = 'wrong'
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'value.json'; probe.write(path, value)
            with self.assertRaises(AssertionError):
                probe.verify_host_and_runtime(
                    probe.pin(BASE / 'validation/independent_prevalidation_host_identity_review_001.json'), probe.pin(path))

    def test_fresh_novel_candidate_trainable(self):
        row = candidate_row(); before = copy.deepcopy(row)
        result = probe.proposal_assessment(row, classifier)
        self.assertTrue(result['contract_valid']); self.assertTrue(result['trainable'])
        self.assertEqual(row, before)

    def test_empty_valid_decision_not_trainable(self):
        row = candidate_row(); row.update(accepted=[], valid_stop=True, citations_bound=False)
        result = probe.proposal_assessment(row, classifier)
        self.assertTrue(result['contract_valid']); self.assertFalse(result['trainable'])

    def test_valid_research_action_not_trainable(self):
        row = candidate_row(); row.update(accepted=[], actions=[{'action': 'inspect_ensemble'}])
        result = probe.proposal_assessment(row, classifier)
        self.assertTrue(result['contract_valid']); self.assertFalse(result['trainable'])
        self.assertTrue(result['research_action_unexecuted'])

    def test_pending_duplicate_preserves_raw_failure(self):
        self.check_duplicate('no_pending_duplicates')

    def test_measured_duplicate_preserves_raw_failure(self):
        self.check_duplicate('no_measured_duplicates')

    def check_duplicate(self, key):
        row = candidate_row(); row.update({key: False, 'passed': False, 'production_admission_passed': False})
        original = copy.deepcopy(row)
        first = probe.proposal_assessment(row, classifier)
        self.assertTrue(first['contract_valid']); self.assertFalse(first['trainable'])
        followup = classifier.classify(row, {'status': 'PASS', 'fresh_feedback_checked': True})
        self.assertTrue(followup['feedback_chain_confirmed'])
        self.assertTrue(followup['ordinary_novelty_duplicate_only'])
        self.assertFalse(followup['followup_recipe_trained']); self.assertEqual(row, original)

    def test_invalid_citation_fails_even_if_duplicate(self):
        row = candidate_row(); row.update(no_measured_duplicates=False, passed=False,
                                         production_admission_passed=False, citations_bound=False)
        self.assertFalse(probe.proposal_assessment(row, classifier)['contract_valid'])

    def test_any_raw_planner_rejection_stays_failure(self):
        row = candidate_row(); row.update(raw_rejections=1, passed=False, production_admission_passed=False)
        self.assertFalse(probe.proposal_assessment(row, classifier)['contract_valid'])

    def test_latch_blocks_duplicate_exception(self):
        row = candidate_row(); row.update(no_pending_duplicates=False, passed=False,
                                         production_admission_passed=False,
                                         terminal_admission_failure={'reason': 'unknown_fact_id'})
        self.assertFalse(probe.proposal_assessment(row, classifier)['contract_valid'])

    def test_timeout_and_extra_role_never_trainable(self):
        for update in ({'production_request_outcome': 'timeout'}, {'additional_role_requested': 'feature_code'}):
            row = candidate_row(); row.update(update)
            self.assertFalse(probe.proposal_assessment(row, classifier)['trainable'])

    def test_one_call_site_no_retry_loop(self):
        module = ast.parse((BASE / 'scripts/probe_citation_scope.py').read_text())
        run = next(x for x in module.body if isinstance(x, ast.FunctionDef) and x.name == 'run')
        self.assertFalse(any(isinstance(x, ast.While) for x in ast.walk(run)))
        invocations = [x for x in ast.walk(run) if isinstance(x, ast.Call) and isinstance(x.func, ast.Attribute)
                       and isinstance(x.func.value, ast.Name) and x.func.value.id == 'recorder' and x.func.attr == 'one']
        self.assertEqual(len(invocations), 1)

    def test_transparent_recorder_and_classifier_unchanged(self):
        old = ROOT / 'versions/v41_rev17_empty_decision_wire/scripts'
        for name in ('record_production_decision.py', 'feedback_receipt.py'):
            self.assertEqual((BASE / 'scripts' / name).read_bytes(), (old / name).read_bytes())

    def test_actual_training_implementation_unchanged_after_bindings(self):
        new = (BASE / 'scripts/validate_execution.py').read_text()
        old = (ROOT / 'versions/v41_rev17_empty_decision_wire/scripts/validate_execution.py').read_text()
        expected = old.replace('v41_rev17', 'v41_rev18')
        expected = expected.replace('v41_rev16_child_metadata_wire_candidate_flat.zip',
                                    'v41_rev17_empty_decision_wire_candidate_flat.zip')
        expected = expected.replace('ee64e493c9cc00bfccb29ca74badca07e2d0ecbbf604361b796bde42dfab5b0d', probe.PARENT_SHA)
        expected = expected.replace('v41_rev11_three_hour_20261025', 'v41_rev12_three_hour_20261025')
        expected = expected.replace('probe_empty_decision.py', 'probe_citation_scope.py')
        expected = expected.replace('regression_empty_decision_context', 'regression_latest_measured_context')
        expected = expected.replace('classification_latest_measured_context', 'classification_citation_failure_context')
        self.assertEqual(ast.dump(ast.parse(new)), ast.dump(ast.parse(expected)))


if __name__ == '__main__':
    unittest.main()
