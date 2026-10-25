"""No-fit contracts for the retrospective v7 diagnostic comparison."""
import importlib.util
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('v7_diagnostics', ROOT / 'experiments/v17_platform_zero_20261021/run_v7_diagnostics.py')
r = importlib.util.module_from_spec(spec)
spec.loader.exec_module(r)


class DiagnosticControlTests(unittest.TestCase):
    def test_both_completions_required_before_any_label_load(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / 'comparison_plan.json'
            with (patch.object(r, 'verify', return_value=({}, {}, {})),
                  patch.object(r, 'completed', side_effect=ValueError('second attempt missing')),
                  patch('numpy.load') as labels):
                with self.assertRaises(ValueError):
                    r.evaluate(SimpleNamespace(protocol=path))
            labels.assert_not_called()
            self.assertFalse((path.parent / 'evaluation_started.json').exists())

    def test_old_supported_runtime_is_valid_without_modern_fields_or_full_refit_claim(self):
        result = {'checks': {k: True for k in r.BASE_CHECKS},
            'runtime': {'budget_seconds': 10620, 'threads': 8, 'memory_limit_mb': 26000,
                        'affinity_cpus': list(range(8)), 'submission_provenance': {'full_refit_complete': False}},
            'report': {'llm_usage': {'calls_attempted': 0, 'max_calls': 12, 'max_output_tokens': 64000}}}
        status = r.control_status(result)
        self.assertTrue(status['csv_runtime_contract_passed'])
        self.assertFalse(status['full_refit_complete'])
        self.assertFalse(status['modern_evidence_schema_required'])
        result['runtime']['memory_limit_mb'] = 8192
        self.assertFalse(r.control_status(result)['csv_runtime_contract_passed'])

    def test_cpu_release_gate_blocks_before_executor_start(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / 'comparison_plan.json'
            with (patch.object(r, 'verify', return_value=({}, {}, {})),
                  patch.object(r, 'PUBLIC_DONE', Path(temp) / 'missing.json'),
                  patch.object(r.executor, 'run') as dispatch):
                with self.assertRaises(ValueError):
                    r.run(SimpleNamespace(protocol=path))
            dispatch.assert_not_called()

    def test_comparison_contract_allows_only_archive_and_creation_changes(self):
        old = {'archive': 'v17', 'archive_sha256': 'a', 'previous_archive': 'v17',
               'previous_archive_sha256': 'a', 'created_utc': 'old',
               'settings': {'seed': 20261025, 'trials': 72}, 'cases': {'case': {'input': 'fixed'}}}
        new = {**old, 'archive': 'v7', 'archive_sha256': 'b', 'created_utc': 'new'}
        self.assertTrue(r.same_inputs_settings(old, new))
        self.assertFalse(r.same_inputs_settings(old, {**new, 'settings': {'seed': 2026, 'trials': 72}}))
        self.assertFalse(r.same_inputs_settings(old, {**new, 'cases': {}}))

    def test_freeze_writes_source_receipt_before_old_results_are_read(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source, execution, archive = [root / n for n in ('old_plan.json', 'old_protocol.json', 'v7.zip')]
            for path in (source, execution, archive):
                path.write_text('{}')
            output = root / 'new'
            old = {'archive_sha256': r.V17_SHA, 'settings': r.previous.SETTINGS,
                'cases': {case: {'path': str(r.ROOT / '.local_setup/v16_original/cases' / case),
                                'input_sha256': {'task.md': 'fixed'}, 'evaluator_sha256': 'opaque'} for case in r.CASES}}
            source_plan = {'executor_protocol': str(execution), 'executor_protocol_sha256': r.executor.digest(execution)}
            original_digest = r.executor.digest

            def digest(path):
                return r.V7_SHA if Path(path) == archive else original_digest(path)

            def origin(protocol, old_protocol, case, mode):
                frozen = json.loads((output / 'source_input_freeze.json').read_text())
                self.assertIs(frozen['v17_results_read'], False)
                self.assertIs(frozen['outer_labels_loaded'], False)
                return {key: key + '_' + case for key in ('result_path', 'receipt_path', 'prediction_path',
                                                         'result_sha256', 'receipt_sha256', 'prediction_sha256')}

            with (patch.object(r.previous, 'verify', return_value=(source_plan, old)),
                  patch.object(r.executor, 'digest', side_effect=digest),
                  patch.object(r.executor, 'release_files'), patch.object(r.executor, 'verify_protocol'),
                  patch.object(r, 'origin_receipt', side_effect=origin) as results,
                  patch.object(r, 'check_launch'), patch('numpy.load') as labels):
                self.assertEqual(r.freeze(SimpleNamespace(source_plan=source, archive=archive, output_root=output)), 0)
            self.assertEqual(results.call_count, 2)
            labels.assert_not_called()
            self.assertEqual(json.loads((output / 'comparison_plan.json').read_text())['new_attempts'], 2)


if __name__ == '__main__':
    unittest.main()
