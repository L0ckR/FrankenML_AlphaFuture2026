import copy
import importlib.util
from pathlib import Path
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('v25_context_erratum_tested', ROOT / 'scripts/audit_v25_context_erratum.py')
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)


class ContextErratumTests(unittest.TestCase):
    def setUp(self):
        self.runner = m.load_runner()
        self.source = 'self._log("configuration", {"model": self.model, "enabled": True})'
        self.environment = dict(self.runner.ARM_CONTEXT['subset_v25']['environment'])
        self.summary = {'window_tokens': 65536, 'reply_reserve_tokens': 8192,
                        'template_overhead_reserved_tokens': 1024, 'explicit_payload_char_cap': None,
                        'tokenizer_reference': 'Qwen/Qwen3.8-27B', 'runtime_downloads': False,
                        'server_output_limit_set': False}
        self.usage = {'context_budget': self.summary}
        self.measurement = {'fits': True, 'window_tokens': 65536, 'system_tokens': 1000,
                            'content_tokens': 55320, 'input_tokens': 57344, 'total_budgeted_tokens': 65536,
                            'template_overhead_reserved_tokens': 1024, 'reserved_response_tokens': 8192,
                            'packing_slack_tokens': 0, 'explicit_payload_char_cap': None,
                            'server_template_exact': False, 'server_output_limit_set': False,
                            'token_count_method': 'qwen3.8_reference_bpe', 'text_token_count_exact_for_reference': True}
        self.events = [{'event': 'configuration', 'model': 'synthetic', 'enabled': True},
                       {'event': 'request', 'call': 1, 'context_budget': self.measurement}]

    def audit(self):
        return m.audit_context(self.runner, self.environment, self.usage, self.events, self.source)['corrected_context_audit']

    def test_absent_initial_budget_matches_source_and_does_not_false_fail(self):
        raw = self.runner.context_audit('subset_v25', self.environment, self.usage, self.events)
        self.assertFalse(raw['passed'])
        self.assertEqual(raw['errors'], [{'reason': 'qwen_reference_context_configuration'}])
        self.assertTrue(self.audit()['passed'])

    def test_real_one_token_over_window_still_fails(self):
        for key in ('content_tokens', 'input_tokens', 'total_budgeted_tokens'):
            self.measurement[key] += 1
        self.assertFalse(self.audit()['passed'])

    def test_missing_usage_budget_is_not_exempted(self):
        self.usage.clear()
        self.assertFalse(self.audit()['passed'])

    def test_missing_request_budget_is_not_exempted(self):
        self.events[1].pop('context_budget')
        self.assertFalse(self.audit()['passed'])

    def test_present_but_invalid_initial_budget_is_not_discarded(self):
        self.events[0]['context_budget'] = {**self.summary, 'reply_reserve_tokens': 0}
        self.assertFalse(self.audit()['passed'])

    def test_source_claiming_budget_requires_budget_in_event(self):
        self.source = 'self._log("configuration", {"context_budget": self.summary})'
        self.assertFalse(self.audit()['passed'])

    def test_duplicate_or_absent_configuration_remains_failure(self):
        self.events.insert(0, copy.deepcopy(self.events[0]))
        self.assertFalse(self.audit()['passed'])
        self.events = self.events[2:]
        self.assertFalse(self.audit()['passed'])

    def test_dynamic_unknown_schema_is_not_excused(self):
        self.source = 'self._log("configuration", {**self.extra})'
        with self.assertRaisesRegex(ValueError, 'Dynamic'):
            self.audit()

    def test_unrelated_failure_or_execution_error_cannot_be_promoted_to_pass(self):
        receipt = {'completed': True, 'error': None,
                   'checks': {'release_context_policy': False, 'full_refit_complete': False}}
        self.assertFalse(m.corrected_technical_status(receipt, {'passed': True})['passed'])
        receipt['checks']['full_refit_complete'] = True
        self.assertTrue(m.corrected_technical_status(receipt, {'passed': True})['passed'])
        receipt['error'] = 'execution_failure'
        self.assertFalse(m.corrected_technical_status(receipt, {'passed': True})['passed'])

    def test_observer_receives_separate_check_counts_without_mutating_raw(self):
        receipt = {'completed': True, 'error': None,
                   'checks': {'release_context_policy': False, 'full_refit_complete': True}}
        before = copy.deepcopy(receipt)
        result = m.corrected_technical_status(receipt, {'passed': True})
        self.assertEqual(result['check_counts'], {'total': 2, 'passed': 2, 'failed': 0})
        self.assertEqual(m.check_counts(receipt['checks']), {'total': 2, 'passed': 1, 'failed': 1})
        self.assertEqual(receipt, before)

    def test_observer_api_rejects_unknown_case_before_receipt_read(self):
        with patch.object(m, 'load_context', return_value=(Path('/plan'), None, {'schedule': []}, {}, '')), \
             patch.object(m, 'verify_receipt') as read_receipt:
            with self.assertRaisesRegex(ValueError, 'Unknown'):
                m.audit_completed_receipt('/plan', 'undeclared')
            read_receipt.assert_not_called()


if __name__ == '__main__':
    unittest.main()
