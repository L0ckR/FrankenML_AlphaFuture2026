"""Outer labels stay sealed until all modes finish; scores use declared labels."""
from __future__ import annotations
import json
import copy
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import zipfile

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import run_v16_transfer as runner


class TransferProtocolTests(unittest.TestCase):
    def test_original_revealed_metadata_overrides_fresh_or_independent_claims(self):
        cases = {'original': {'metadata': {'diagnostic': True, 'audit_labels_previously_revealed': True,
            'fresh_holdout': True, 'independent_holdout': True, 'frozen_before_any_model_run': False,
            'split': {'kind': 'fixed_external_npz', 'path': '/prior/split.npz', 'sha256': 'source_hash',
                      'no_new_split_or_seed_selection': True}}}}
        scope = runner.comparison_scope(cases)
        self.assertEqual(scope['evaluation_scope'], 'previously_exposed_original_task_development_diagnostic')
        per_case = scope['case_evaluation_scope']['original']
        self.assertFalse(per_case['fresh_holdout_claimed'])
        self.assertFalse(per_case['independent_holdout_claimed'])
        self.assertTrue(per_case['audit_labels_previously_revealed'])
        self.assertEqual(per_case['source_split']['sha256'], 'source_hash')
        self.assertIn('Earlier development used', scope['selection_rule'])
        self.assertFalse(any('Synthetic mechanism' in text for text in scope['limitations']))

    def test_nested_prior_exposure_is_preserved_and_mixed_suite_is_not_fresh(self):
        scope = runner.comparison_scope({
            'original': {'metadata': {'split': {'audit_labels_previously_revealed': True}}},
            'new': {'metadata': {'is_synthetic': False, 'frozen_before_any_model_run': True}}})
        self.assertEqual(scope['evaluation_scope'], 'mixed_transfer_and_development_diagnostics')
        self.assertTrue(scope['case_evaluation_scope']['original']['diagnostic'])
        self.assertFalse(scope['case_evaluation_scope']['new']['diagnostic'])
        self.assertFalse(any('Synthetic mechanism' in text for text in scope['limitations']))

    def test_synthetic_limitations_only_appear_for_declared_synthetic_cases(self):
        cases = {'public': {'metadata': {'is_synthetic': False}}}
        plain = runner.comparison_scope(cases)
        self.assertTrue(plain['limitations'][0].startswith('1 frozen comparison cases'))
        self.assertFalse(any('Synthetic mechanism' in text for text in plain['limitations']))
        cases['mechanism'] = {'metadata': {'is_synthetic': True}}
        synthetic = runner.comparison_scope(cases)
        self.assertTrue(synthetic['limitations'][0].startswith('2 frozen comparison cases'))
        self.assertTrue(any('Synthetic mechanism cases: mechanism.' in text for text in synthetic['limitations']))
        self.assertFalse(any('recurring entities' in text for text in synthetic['limitations']))

    def test_old_unused_preflight_protocol_must_be_resealed(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'protocol.json'
            runner.write_json(path, {'purpose': 'v16_frozen_transfer_comparison', 'modes': list(runner.MODES)})
            with self.assertRaisesRegex(ValueError, 'older preflight freezes require a new run root'):
                runner.verify_protocol(path)

    def receipts(self, root, protocol, protocol_path):
        for name in protocol['cases']:
            for mode in runner.MODES:
                directory = root / 'runs' / mode / name
                directory.mkdir(parents=True)
                receipt = {'completed': True, 'protocol_sha256': runner.digest(protocol_path), 'case': name,
                    'mode': mode, 'archive_sha256': protocol['previous_archive_sha256'] if mode == 'previous_offline'
                    else protocol['archive_sha256'], 'outer_labels_opened': False, 'submission_sha256': None}
                runner.write_json(directory / 'prediction_freeze.json', receipt)
                runner.write_json(directory / 'result.json', {**receipt, 'passed_pre_outer': False,
                    'wall_seconds': 0, 'report': {}, 'llm_audit': {'passed': False}})

    def protocol(self, root):
        protocol = {'cases': {'one': {}, 'two': {}}, 'archive': '/unused/current.zip',
                    'previous_archive': '/unused/previous.zip', 'archive_sha256': 'current',
                    'previous_archive_sha256': 'previous'}
        path = root / 'protocol.json'
        runner.write_json(path, protocol)
        return protocol, path

    def test_incomplete_suite_blocks_before_first_label_load(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            protocol, path = self.protocol(root)
            self.receipts(root, protocol, path)
            (root / 'runs/adaptive/two/result.json').unlink()
            with patch.object(runner, 'verify_protocol', return_value=protocol), patch('numpy.load') as labels:
                with self.assertRaises(ValueError):
                    runner.evaluate(SimpleNamespace(protocol=path))
            labels.assert_not_called()
            self.assertFalse((root / 'evaluation_started.json').exists())

    def test_all_failed_runs_still_complete_barrier_without_inventing_predictions(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            protocol, path = self.protocol(root)
            self.receipts(root, protocol, path)
            results = runner.completed_runs(path, protocol)
            self.assertEqual(len(results), 6)
            self.assertFalse(any(r['passed_pre_outer'] for r in results.values()))

    def test_any_changed_prediction_blocks_whole_suite(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            protocol, path = self.protocol(root)
            self.receipts(root, protocol, path)
            directory = root / 'runs/offline/one'
            (directory / 'task').mkdir()
            prediction = directory / 'task/submission.csv'
            prediction.write_text('id,target\na,1\n')
            for filename in ('result.json', 'prediction_freeze.json'):
                value = runner.read_json(directory / filename)
                value['submission_sha256'] = runner.digest(prediction)
                runner.write_json(directory / filename, value)
            prediction.write_text('id,target\na,2\n')
            with self.assertRaisesRegex(ValueError, 'Frozen prediction changed'):
                runner.completed_runs(path, protocol)

    def test_prediction_without_hash_is_rejected_even_for_failed_run(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            protocol, path = self.protocol(root)
            self.receipts(root, protocol, path)
            prediction = root / 'runs/offline/one/task/submission.csv'
            prediction.parent.mkdir()
            prediction.write_text('id,target\na,1\n')
            with self.assertRaisesRegex(ValueError, 'lacks a completion hash'):
                runner.completed_runs(path, protocol)

    def test_evaluation_cannot_restart_after_lock_even_without_final_comparison(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            protocol, path = self.protocol(root)
            self.receipts(root, protocol, path)
            (root / 'evaluation_started.json').write_text('{}')
            with patch.object(runner, 'verify_protocol', return_value=protocol), patch('numpy.load') as labels:
                with self.assertRaises(FileExistsError):
                    runner.evaluate(SimpleNamespace(protocol=path))
            labels.assert_not_called()

    def test_classification_metric_uses_full_declared_classes_and_string_labels(self):
        meta = {'metric': 'macro_f1', 'class_labels': ['common', 'rare', 'absent']}
        score = runner.metric_values(meta, np.array(['common', 'rare']), np.array(['common', 'common']), None, None)
        self.assertAlmostEqual(score['macro_f1'], (2 / 3) / 3)
        self.assertEqual(score['accuracy'], .5)
        with self.assertRaises(ValueError):
            runner.metric_values(meta, np.array(['unknown']), np.array(['common']), None, None)

    def test_csv_shape_class_domain_and_order_are_checked_without_labels(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / 'data').mkdir()
            pd.DataFrame({'row_id': ['a', 'b'], 'x': [1, 2]}).to_csv(root / 'data/test.csv', index=False)
            pd.DataFrame({'row_id': ['a', 'b'], 'target': ['A', 'A']}).to_csv(root / 'data/sample_submission.csv', index=False)
            case = {'path': str(root), 'metadata': {'id_columns': ['row_id'], 'target': 'target',
                    'metric': 'macro_f1', 'class_labels': ['A', 'B']}}
            prediction = root / 'submission.csv'
            for ids, values, valid in [(['a', 'b'], ['A', 'B'], True), (['b', 'a'], ['A', 'B'], False),
                                       (['a', 'b'], ['A', 'C'], False), (['a', 'b'], ['A', None], False)]:
                pd.DataFrame({'row_id': ids, 'target': values}).to_csv(prediction, index=False)
                with patch('numpy.load') as labels:
                    if valid:
                        runner.prediction_frame(prediction, case)
                    else:
                        with self.assertRaises(ValueError):
                            runner.prediction_frame(prediction, case)
                    labels.assert_not_called()

    def test_zip_rejects_path_traversal_and_nonpython_assets(self):
        for bad in ('../escape.py', 'nested/code.py', 'weights.bin'):
            with self.subTest(bad=bad), tempfile.TemporaryDirectory() as directory:
                archive = Path(directory) / 'release.zip'
                with zipfile.ZipFile(archive, 'w') as z:
                    z.writestr('solution.py', 'pass')
                    z.writestr('requirements.txt', '')
                    z.writestr(bad, 'pass')
                with self.assertRaises(ValueError):
                    runner.release_files(archive)


class ResearchProvenanceTests(unittest.TestCase):
    def evidence(self):
        trials = [{'trial_id': name, 'status': 'ok', 'score': score, 'utility': -score,
                   'candidate': {'family': 'linear', 'params': {'alpha': index + 1}},
                   'semantic_fingerprint': 'recipe_' + name}
                  for index, (name, score) in enumerate((('t0', 3.), ('t1', 2.)))]
        result = {'trial_id': 'research_000', 'tool': 'validate_recipe_pair', 'status': 'ok',
                  'action': {'tool': 'validate_recipe_pair', 'trial_id': 't1', 'baseline_trial_id': 't0'},
                  'score': None, 'utility': None, 'evaluations': {'candidate': [], 'baseline': []},
                  'diagnostics': {'validation_audit': {'paired_folds': 2, 'mean_utility_gain': 1., 'min_utility_gain': 1.}}}
        fits = []
        for index in range(2):
            for side, source in [('baseline', trials[0]), ('candidate', trials[1])]:
                fit_id = f'research_000_f{index}_{side}'
                row = {'fold_id': f'secondary_{index}', 'split_hash': f'split_{index}',
                       'fit_trial_id': fit_id, 'status': 'ok', 'score': source['score'] + index,
                       'metric': 'rmse', 'time_cap_seconds': 30.}
                result['evaluations'][side].append(row)
                fits.append({**copy.deepcopy(source), 'trial_id': fit_id, 'score': row['score'],
                             'purpose': 'secondary_validation', 'split_hash': row['split_hash'],
                             'worker_started': True, 'training_completed': True})
        results = [result]
        event = {'event': 'request', 'call': 2, 'evidence_summary': {
            'research_result_evidence': [{k: result[k] for k in ('trial_id', 'tool', 'action', 'status', 'score', 'utility')}],
            'observed_facts': [{'fact_id': 'research_000:validation_audit.mean_utility_gain', 'value': 1.}]}}
        return trials, [event], results, fits

    def test_pair_facts_are_bound_to_fixed_recipes_and_secondary_workers(self):
        audit = runner.audit_research(*self.evidence(), 'adaptive')
        self.assertTrue(audit['passed'], audit)
        self.assertEqual(audit['verified_result_ids'], ['research_000'])
        self.assertEqual(audit['secondary_fit_count'], 4)
        self.assertEqual(len(audit['verified_visible_facts']), 1)

    def test_catalogue_without_tool_provenance_fails(self):
        trials, events, results, fits = self.evidence()
        events[0]['evidence_summary'].pop('research_result_evidence')
        audit = runner.audit_research(trials, events, results, fits, 'adaptive')
        self.assertFalse(audit['passed'])
        self.assertIn('research_fact_missing_provenance', [e['reason'] for e in audit['errors']])

    def test_request_result_identity_and_gain_must_match_saved_results(self):
        for change in ('identity', 'gain'):
            with self.subTest(change=change):
                trials, events, results, fits = self.evidence()
                if change == 'identity':
                    events[0]['evidence_summary']['research_result_evidence'][0]['action'] = {'tool': 'inspect_trial'}
                else:
                    events[0]['evidence_summary']['observed_facts'][0]['value'] = 10.
                self.assertFalse(runner.audit_research(trials, events, results, fits, 'adaptive')['passed'])

    def test_fit_split_recipe_worker_evidence_and_arithmetic_are_independently_checked(self):
        for field, value in [('split_hash', 'wrong'), ('candidate', {'family': 'different'}),
                             ('semantic_fingerprint', 'wrong'), ('training_completed', False), ('score', 9.)]:
            with self.subTest(field=field):
                trials, events, results, fits = self.evidence()
                fits[0][field] = value
                self.assertFalse(runner.audit_research(trials, events, results, fits, 'adaptive')['passed'])
        trials, events, results, fits = self.evidence()
        results[0]['diagnostics']['validation_audit']['mean_utility_gain'] = 99.
        self.assertFalse(runner.audit_research(trials, events, results, fits, 'adaptive')['passed'])

    def test_failed_pair_has_no_invented_gain_and_missing_success_worker_fails(self):
        trials, events, results, fits = self.evidence()
        self.assertFalse(runner.audit_research(trials, events, results, fits[:-1], 'adaptive')['passed'])
        for row in results[0]['evaluations']['candidate']:
            row.update(status='unavailable', score=None)
        fits = [f for f in fits if f['trial_id'].endswith('_baseline')]
        results[0].update(status='unavailable')
        results[0]['diagnostics']['validation_audit'].update(paired_folds=0, mean_utility_gain=None, min_utility_gain=None)
        self.assertTrue(runner.audit_research(trials, [], results, fits, 'adaptive')['passed'])

    def test_cached_replay_requires_prior_verified_result_and_no_new_training(self):
        trials, events, results, fits = self.evidence()
        cached = copy.deepcopy(results[0])
        cached.update(trial_id='research_001', cached_from='research_000', new_training_performed=False)
        results.append(cached)
        self.assertTrue(runner.audit_research(trials, events, results, fits, 'adaptive')['passed'])
        cached['diagnostics']['validation_audit']['paired_folds'] = 3
        self.assertFalse(runner.audit_research(trials, events, results, fits, 'adaptive')['passed'])

    def test_empty_offline_and_unavailable_action_are_honest_outcomes(self):
        self.assertTrue(runner.audit_research([], [], [], [], 'previous_offline')['passed'])
        trials, _, results, _ = self.evidence()
        results[0].update(status='unavailable', reason='Insufficient budget')
        results[0].pop('evaluations')
        results[0].pop('diagnostics')
        self.assertTrue(runner.audit_research(trials, [], results, [], 'adaptive')['passed'])
        self.assertFalse(runner.audit_research(trials, [], results, [], 'offline')['passed'])

    def test_inspection_cannot_relabel_a_different_trial_outcome(self):
        trials, _, _, _ = self.evidence()
        result = {'trial_id': 'research_000', 'tool': 'inspect_trial', 'action': {'tool': 'inspect_trial', 'trial_id': 't0'},
                  'status': 'ok', 'score': 3., 'utility': -3., 'retrieved_trial_id': 't0',
                  'new_training_performed': False, 'experiment': copy.deepcopy(trials[0])}
        self.assertTrue(runner.audit_research(trials, [], [result], [], 'adaptive')['passed'])
        result['score'] = 2.
        self.assertFalse(runner.audit_research(trials, [], [result], [], 'adaptive')['passed'])


if __name__ == '__main__':
    unittest.main()
