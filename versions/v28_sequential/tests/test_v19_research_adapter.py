"""Independent provenance checks; no model/data/API/evaluator access."""
import copy
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import v19_benchmark_adapter as adapter


def pair():
    trials = [{'trial_id': f't{i}', 'status': 'ok', 'score': 2. - i, 'utility': -2. + i,
               'elapsed_seconds': 1., 'candidate': {'family': 'linear', 'params': {'alpha': i + 1}, 'features': {}},
               'semantic_fingerprint': f'fp{i}', 'effective_config': {'family': 'linear', 'params': {'alpha': i + 1}, 'features': {}}}
              for i in range(2)]
    result = {'trial_id': 'research_000', 'tool': 'validate_recipe_pair', 'status': 'ok', 'score': None, 'utility': None,
              'action': {'tool': 'validate_recipe_pair', 'trial_id': 't1', 'baseline_trial_id': 't0'},
              'new_training_performed': True, 'actual_model_fits': 4, 'reused_model_fits': 0,
              'validation_plan': {'folds_created': 2}, 'evaluations': {'baseline': [], 'candidate': []}}
    fits = []
    for fold in ('a', 'b'):
        for side, trial in zip(('baseline', 'candidate'), trials):
            fit = copy.deepcopy(trial)
            fit.update(trial_id=f'research_000_{fold}_{side}', purpose='secondary_validation',
                       split_hash=fold, worker_started=True, training_completed=True,
                       execution_settings={'seed': 3, 'threads': 1, 'memory_mb': 2048, 'time_cap_seconds': 15.})
            identity = dict(recipe=fit['effective_config'], split_hash=fold, **fit['execution_settings'])
            result['evaluations'][side].append({'fold_id': fold, 'fit_trial_id': fit['trial_id'],
                'split_hash': fold, 'status': 'ok', 'metric': 'rmse', 'score': fit['score'], 'time_cap_seconds': 15.,
                'cached_fit': False, 'execution_identity': identity, 'execution_identity_sha256': adapter._sha(identity)})
            fits.append(fit)
    result['diagnostics'] = {'validation_audit': {'paired_folds': 2, 'mean_utility_gain': 1., 'min_utility_gain': 1.,
        'missing_or_failed_folds': 0, 'folds': [{'fold_id': f, 'split_hash': f, 'candidate_status': 'ok', 'parent_status': 'ok',
            'candidate_score': 1., 'parent_score': 2., 'utility_gain': 1.} for f in ('a', 'b')]}}
    return trials, [result], fits


class ResearchAdapterTests(unittest.TestCase):
    def audit(self, trials, results, fits, events=()):
        return adapter.audit_research(trials, events, results, fits, 'adaptive')

    def test_baseline_paired_provenance_and_arithmetic(self):
        result = self.audit(*pair())
        self.assertTrue(result['passed'], result)
        self.assertEqual(result['secondary_fit_count'], 4)

    def test_bad_recipe_score_hash_or_physical_count_rejected(self):
        for kind in ('recipe', 'score', 'hash', 'count', 'settings'):
            trials, results, fits = pair()
            if kind == 'recipe': fits[0]['candidate']['params']['alpha'] = 99; fits[0]['effective_config']['params']['alpha'] = 99
            if kind == 'score': fits[0]['score'] = 99
            if kind == 'hash': results[0]['evaluations']['baseline'][0]['split_hash'] = 'fake'
            if kind == 'count': results[0]['actual_model_fits'] = 0
            if kind == 'settings': fits[0]['execution_settings']['seed'] = 123
            with self.subTest(kind=kind): self.assertFalse(self.audit(trials, results, fits)['passed'])

    def test_cache_reuse_requires_identical_successful_physical_receipt(self):
        trials, results, fits = pair()
        repeated = copy.deepcopy(results[0]); repeated['trial_id'] = 'research_001'
        repeated.update(new_training_performed=False, actual_model_fits=0, reused_model_fits=4)
        for rows in repeated['evaluations'].values():
            for row in rows: row['cached_fit'] = True
        results.append(repeated)
        self.assertTrue(self.audit(trials, results, fits)['passed'])
        repeated['evaluations']['baseline'][0]['execution_identity']['time_cap_seconds'] = 16.
        repeated['evaluations']['baseline'][0]['execution_identity_sha256'] = adapter._sha(repeated['evaluations']['baseline'][0]['execution_identity'])
        self.assertFalse(self.audit(trials, results, fits)['passed'])

    def test_whole_result_replay_cannot_claim_new_fits_or_changed_data(self):
        trials, results, fits = pair()
        repeat = copy.deepcopy(results[0]); repeat.update(trial_id='research_001', cached_from='research_000',
            actual_model_fits=0, reused_model_fits=4, new_training_performed=False, evaluations_describe_cached_source_action=True)
        results.append(repeat)
        self.assertTrue(self.audit(trials, results, fits)['passed'])
        repeat['actual_model_fits'] = 4
        self.assertFalse(self.audit(trials, results, fits)['passed'])

    def test_planned_unexecuted_fold_cannot_disappear(self):
        trials, results, fits = pair()
        results[0]['validation_plan']['folds_created'] = 3
        self.assertFalse(self.audit(trials, results, fits)['passed'])
        results[0]['acceptance_criterion'] = {'minimum_utility_gain': 0., 'require_all_folds': True}
        self.assertEqual(adapter._acceptance(results[0])['evaluation'], 'insufficient_evidence')

    def test_distribution_visible_facts_bound_to_requested_saved_values(self):
        report = {'labels_used': False, 'quality_estimated': False, 'features': [
            {'feature': 'x', 'kind': 'numeric', 'quantile_levels': [.5], 'splits': {'train': {'quantiles': [7.]}}}]}
        result = {'trial_id': 'research_000', 'tool': 'inspect_data', 'status': 'ok',
            'action': {'tool': 'inspect_data', 'trial_id': None, 'columns': ['x']}, 'retrieved_trial_id': None,
            'new_training_performed': False, 'model_training_performed': False, 'inspection': report}
        event = {'event': 'request', 'call': 1, 'evidence_summary': {'research_result_evidence': [copy.deepcopy(result)],
            'observed_facts': [{'fact_id': 'research_000:inspection.0.train.median', 'value': 7.}]}}
        self.assertTrue(self.audit([], [result], [], [event])['passed'])
        event['evidence_summary']['research_result_evidence'][0]['inspection']['features'][0]['splits']['train']['quantiles'][0] = 8.
        self.assertFalse(self.audit([], [result], [], [event])['passed'])

    def test_distribution_does_not_authorize_undelivered_number(self):
        result = {'trial_id': 'research_000', 'tool': 'inspect_data', 'status': 'ok',
            'action': {'tool': 'inspect_data', 'trial_id': None, 'columns': ['x']}, 'retrieved_trial_id': None,
            'new_training_performed': False, 'model_training_performed': False,
            'inspection': {'labels_used': False, 'quality_estimated': False, 'features': [
                {'feature': 'x', 'splits': {'train': {'rows': 100}}}]}}
        visible = copy.deepcopy(result); visible.pop('inspection')
        event = {'event': 'request', 'evidence_summary': {'research_result_evidence': [visible],
            'observed_facts': [{'fact_id': 'research_000:inspection.0.train.rows', 'value': 100}]}}
        self.assertFalse(self.audit([], [result], [], [event])['passed'])

    def test_memory_only_evidence_retains_provenance_and_checks_criterion(self):
        trials, results, fits = pair()
        results[0]['acceptance_criterion'] = {'minimum_utility_gain': 2., 'require_all_folds': True}
        memory = {'trial_id': 'research_000', 'summary_only': True, 'mean_utility_gain': 1.,
                  'acceptance': {'evaluation': 'failed', 'machine_evaluated': True}}
        event = {'event': 'request', 'evidence_summary': {'research_memory': {'negative_secondary_comparisons': [memory]},
            'observed_facts': [{'fact_id': 'research_000:acceptance.evaluation', 'value': 'failed'}]}}
        self.assertTrue(self.audit(trials, results, fits, [event])['passed'])
        memory['acceptance']['evaluation'] = 'passed'
        event['evidence_summary']['observed_facts'][0]['value'] = 'passed'
        self.assertFalse(self.audit(trials, results, fits, [event])['passed'])

    def test_unreferenced_secondary_worker_is_not_ignored(self):
        trials, results, fits = pair()
        extra = copy.deepcopy(fits[0]); extra['trial_id'] = 'orphan'; fits.append(extra)
        self.assertFalse(self.audit(trials, results, fits)['passed'])

    def test_exact_code_page_checks_source_bytes(self):
        import hashlib
        source = 'def transform(X):\r\n return X.copy()\r\n'
        page = {'available': True, 'code': source[:20], 'start_offset': 0, 'end_offset': 20,
            'source_reconstructed': False, 'source_sha256': hashlib.sha256(source.encode()).hexdigest(),
            'page_sha256': hashlib.sha256(source[:20].encode()).hexdigest(),
            'truncated': True, 'continuation': {'start_line': 2, 'start_column': 1}}
        self.assertTrue(adapter._code_page_valid(page, {'candidate': {'feature_code': source}}))
        page['code'] = page['code'].replace('\r', '')
        self.assertFalse(adapter._code_page_valid(page, {'candidate': {'feature_code': source}}))

    def test_code_ablation_virtual_baseline_is_exactly_locked(self):
        import hashlib
        trials, results, fits = pair()
        source, result = trials[1], results[0]
        source['candidate']['feature_code'] = 'def transform(X):\n return X.copy()\n'
        source['effective_config']['feature_code_sha256'] = hashlib.sha256(source['candidate']['feature_code'].encode()).hexdigest()
        base = copy.deepcopy(source['candidate']); base.pop('feature_code')
        base_record = {'trial_id': 'research_000_without_code', 'candidate': base, 'elapsed_seconds': 1.}
        result.update(tool='ablate_feature_code', action={'tool': 'ablate_feature_code', 'trial_id': 't1'},
            baseline_source_kind='generated_code_removed_from_locked_candidate',
            candidate_recipe=copy.deepcopy(source['candidate']), baseline_recipe=base,
            candidate_record_sha256=adapter._sha(source), baseline_record_id=base_record['trial_id'],
            baseline_record_sha256=adapter._sha(base_record))
        for side, rows in result['evaluations'].items():
            for row in rows:
                fit = next(f for f in fits if f['trial_id'] == row['fit_trial_id'])
                fit['candidate'] = copy.deepcopy(source['candidate'] if side == 'candidate' else base)
                fit['effective_config'] = {k: v for k, v in source['effective_config'].items()
                                          if side == 'candidate' or k != 'feature_code_sha256'}
                row['execution_identity']['recipe'] = copy.deepcopy(fit['effective_config'])
                row['execution_identity_sha256'] = adapter._sha(row['execution_identity'])
        audit = self.audit(trials, results, fits)
        self.assertTrue(audit['passed'], audit)
        result['baseline_recipe']['params']['alpha'] = 77
        self.assertFalse(self.audit(trials, results, fits)['passed'])


if __name__ == '__main__':
    unittest.main()
