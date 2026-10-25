"""Saved-JSON-only summarizer contracts; no models, API or real evaluator."""
from copy import deepcopy
import hashlib
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('quick_summary_tested', ROOT/'scripts/summarize_v21_quick.py')
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = json.dumps(value, sort_keys=True).encode()
    path.write_bytes(raw)
    return hashlib.sha256(raw).hexdigest()


class SummaryTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        jobs = [{'case': c, 'arm': a, 'seed': 20261028} for c in m.CASES
                for a in (*m.CORE, *((m.OLD,) if c in m.CASES[:2] else ()))]
        self.plan = {'profile': 'quick', 'scope': 'quick', 'attempt_count': 18,
                     'settings': {'seconds': 300}, 'schedule': jobs}
        self.plan_sha = write(self.root/'comparison_plan.json', self.plan)

    def complete(self, failed=None):
        cases = {c: {'case': c, 'metric': 'rmse' if c in (m.CASES[0], m.CASES[3]) else 'macro_f1',
                     'arms': {}, 'llm_vs_offline': {'available': False, 'outcome': 'unavailable_without_llm_response',
                                                  'provider_success_observed': False}} for c in m.CASES}
        for index, job in enumerate(self.plan['schedule']):
            directory = self.root/'runs'/job['arm']/job['case']
            evidence = {'activity': {'primary_attempts': 4, 'primary_successful': 3,
                'llm_usage': {'calls_attempted': 0, 'successful_calls': 0, 'http_successful_calls': 0},
                'parameter_tuning': {'asked': 3, 'observed': 2, 'startup_random_trials_per_study': 8},
                'selected_llm_provenance': {'direct_llm_weight': 0., 'any_llm_provenance_weight': .5}},
                'llm_audit': {'real_responses': 0, 'trained_llm_trials': 0}}
            evidence_sha = write(directory/'evidence.json', evidence)
            passed = index != failed
            receipt = {'completed': True, 'job': job, 'plan_sha256': self.plan_sha,
                'outer_labels_opened': False, 'retry_or_fallback': False, 'checks': {'sample_check': passed},
                'passed': passed, 'artifact_sha256': {'evidence.json': evidence_sha},
                'resource_usage': {'supervised_wall_seconds': 12.5}}
            receipt_sha = write(directory/'harness_receipt.json', receipt)
            cases[job['case']]['arms'][job['arm']] = {'receipt_sha256': receipt_sha,
                'passed_pre_outer': passed, 'passed': passed,
                'outer_metrics': {cases[job['case']]['metric']: .7 if passed else 99.}}
        comparison = {'profile': 'quick', 'scope': 'quick', 'attempt_count': 18, 'completed_attempts': 18,
            'settings': self.plan['settings'], 'plan_sha256': self.plan_sha,
            'all_cohort_attempts_completed_before_labels': True, 'cases': list(cases.values())}
        write(self.root/'comparison.json', comparison)
        return comparison

    def test_progress_without_comparison_is_not_quality_or_error(self):
        result = m.summarize(self.root)
        self.assertEqual(result['completed_attempts'], 0)
        self.assertFalse(result['quality_available'])
        self.assertIn('не опубликовано', m.markdown(result))

    def test_all18_barrier_prevents_reading_premature_comparison(self):
        self.complete()
        first = self.plan['schedule'][0]
        (self.root/'runs'/first['arm']/first['case']/'harness_receipt.json').unlink()
        original = m.load
        def guarded(path, sources):
            self.assertNotEqual(Path(path).name, 'comparison.json')
            return original(path, sources)
        with patch.object(m, 'load', side_effect=guarded):
            result = m.summarize(self.root)
        self.assertEqual(result['completed_attempts'], 17)
        self.assertFalse(result['quality_available'])

    def test_failures_retained_and_no_metrics_or_causal_ancestry_invention(self):
        self.complete(failed=0)
        result = m.summarize(self.root)
        self.assertTrue(result['quality_available'])
        self.assertEqual((result['technical_passed'], result['technical_failed']), (17, 1))
        first = result['rows'][0]
        self.assertIsNone(first['metric_value'])
        self.assertEqual(first['activity']['direct_llm_trained_trials'], 0)
        self.assertEqual(first['activity']['any_llm_provenance_selected_weight'], .5)
        self.assertIsNone(first['activity']['optuna_actual_sampling_phase_counts'])
        self.assertIn('LAMA ограничен', m.markdown(result))
        self.assertNotIn('aggregate_score', result)

    def test_evidence_tampering_blocks_quality(self):
        self.complete()
        job = self.plan['schedule'][0]
        write(self.root/'runs'/job['arm']/job['case']/'evidence.json', {'forged': True})
        result = m.summarize(self.root)
        self.assertFalse(result['quality_available'])
        self.assertEqual(len(result['invalid_receipts']), 1)

    def test_comparison_receipt_mismatch_is_rejected(self):
        value = self.complete()
        value['cases'][0]['arms'][m.CORE[0]]['receipt_sha256'] = '0'*64
        write(self.root/'comparison.json', value)
        with self.assertRaisesRegex(ValueError, 'bound'):
            m.summarize(self.root)

    def test_unknown_counts_remain_unknown_and_secrets_are_redacted(self):
        value = m.activity_summary({'llm_audit': {'provider_failures': [
            {'call': 1, 'status': 'error', 'error': 'oc_sk_fake-secret Bearer abcdef'}]}}, {})
        self.assertIsNone(value['api_attempts'])
        self.assertIsNone(value['direct_llm_trained_trials'])
        self.assertNotIn('fake-secret', str(value))
        self.assertNotIn('abcdef', str(value))

    def test_other_profile_or_schedule_is_rejected(self):
        wrong = deepcopy(self.plan)
        wrong['settings']['seconds'] = 10620
        write(self.root/'comparison_plan.json', wrong)
        with self.assertRaisesRegex(ValueError, 'quick300s'):
            m.summarize(self.root)

    def backend_failure(self):
        self.complete(failed=3)
        # No evaluation: the completed backend failure must already be visible.
        (self.root/'comparison.json').unlink()
        directory = self.root/'runs'/'lightautoml'/m.CASES[0]
        result = {'status': 'failed', 'failure': {'stage': 'search_refit_prediction',
            'type': 'TypeError', 'message': 'Cannot interpret CategoricalDtype as a data type'}}
        result_sha = write(directory/'backend/result.json', result)
        adapter_sha = write(directory/'backend/harness_receipt.json', {'result_sha256': result_sha})
        evidence_path = directory/'evidence.json'
        evidence = json.loads(evidence_path.read_text())
        evidence['backend_result'] = result
        evidence_sha = write(evidence_path, evidence)
        receipt_path = directory/'harness_receipt.json'
        receipt = json.loads(receipt_path.read_text())
        receipt['error'] = 'FileNotFoundError: missing submission.csv'
        receipt['artifact_sha256'].update({'backend/result.json': result_sha,
            'backend/harness_receipt.json': adapter_sha, 'evidence.json': evidence_sha})
        write(receipt_path, receipt)
        return directory

    def test_original_backend_failure_visible_before_evaluation(self):
        self.backend_failure()
        result = m.summarize(self.root)
        self.assertFalse(result['quality_available'])
        rendered = m.markdown(result)
        self.assertIn('stage=search_refit_prediction; TypeError', rendered)
        self.assertIn('CategoricalDtype', rendered)
        self.assertIn('FileNotFoundError', rendered)
        self.assertEqual(result['technical_failed'], 1)

    def test_backend_result_tampering_blocks_json_completion(self):
        directory = self.backend_failure()
        write(directory/'backend/result.json', {'status': 'ok'})
        result = m.summarize(self.root)
        self.assertEqual(result['completed_attempts'], 17)
        self.assertFalse(result['quality_available'])
        self.assertIn('Backend JSON differs', result['invalid_receipts'][0]['error'])


if __name__ == '__main__':
    unittest.main()
