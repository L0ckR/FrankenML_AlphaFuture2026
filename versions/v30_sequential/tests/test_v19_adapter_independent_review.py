"""Independent adapter adversarial fixtures; no agent, data, API or fit imports."""
import copy
import hashlib
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import v19_benchmark_adapter as adapter
from test_v19_research_adapter import pair


def event(visible=(), memory=(), facts=()):
    return {'event': 'request', 'call': 1, 'evidence_summary': {
        'research_result_evidence': list(visible),
        'research_memory': {'negative_secondary_comparisons': list(memory)},
        'observed_facts': list(facts)}}


def distribution():
    return {'trial_id': 'research_000', 'tool': 'inspect_data', 'status': 'ok',
        'action': {'tool': 'inspect_data', 'trial_id': None, 'columns': ['x']},
        'retrieved_trial_id': None, 'new_training_performed': False, 'model_training_performed': False,
        'representation': {'representation': 'raw_features_after_row_code_and_explicit_fitted_transforms',
            'model_training_performed': False, 'transformer_fitted': True,
            'fitted_on': 'primary_training_features_only',
            'fitted_transform_metadata': {'training_rows': 60}},
        'inspection': {'available': True, 'labels_used': False, 'quality_estimated': False,
            'features': [{'feature': 'x', 'kind': 'numeric', 'quantile_levels': [.5],
                'splits': {'train': {'rows': 60, 'quantiles': [2.]}}}]}}


class AdapterIndependentReviewTests(unittest.TestCase):
    def audit(self, trials, results, fits, events=()):
        return adapter.audit_research(trials, events, results, fits, 'adaptive')

    def test_exact_delivered_diagnostics_supports_visible_fold_facts(self):
        trials, results, fits = pair()
        visible = {k: copy.deepcopy(results[0][k]) for k in ('trial_id', 'tool', 'status', 'diagnostics')}
        facts = [{'fact_id': 'research_000:validation_audit.min_utility_gain', 'value': 1.}]
        audit = self.audit(trials, results, fits, [event([visible], facts=facts)])
        self.assertTrue(audit['passed'], audit)

    def test_diagnostic_fold_values_cannot_disagree_with_physical_comparison(self):
        trials, results, fits = pair()
        results[0]['acceptance_criterion'] = {'minimum_utility_gain': 0., 'require_all_folds': True}
        # The physical paired scores and mean/min still say +1/+1. Only the
        # fold ledger is corrupted; acceptance must not trust that ledger alone.
        results[0]['diagnostics']['validation_audit']['folds'][0]['utility_gain'] = -7.
        memory = {'trial_id': 'research_000', 'summary_only': True,
            'mean_utility_gain': 1., 'min_utility_gain': 1., 'paired_folds': 2,
            'acceptance': {'evaluation': 'failed', 'machine_evaluated': True}}
        facts = [{'fact_id': 'research_000:acceptance.evaluation', 'value': 'failed'}]
        audit = self.audit(trials, results, fits, [event(memory=[memory], facts=facts)])
        self.assertFalse(audit['passed'], audit)

    def test_minimal_memory_without_sha_still_locks_candidate_and_baseline(self):
        for field, value in (('candidate_trial_id', 'invented'), ('baseline_trial_id', 'invented'),
                             ('baseline_source_kind', 'invented')):
            trials, results, fits = pair()
            memory = {'trial_id': 'research_000', 'summary_only': True,
                'candidate_trial_id': 't1', 'baseline_trial_id': 't0',
                'baseline_source_kind': 'primary_trial_reference', 'mean_utility_gain': 1.,
                'min_utility_gain': 1., 'paired_folds': 2}
            facts = [{'fact_id': 'research_000:validation_audit.mean_utility_gain', 'value': 1.}]
            self.assertTrue(self.audit(trials, results, fits, [event(memory=[memory], facts=facts)])['passed'])
            memory[field] = value
            with self.subTest(field=field):
                audit = self.audit(trials, results, fits, [event(memory=[memory], facts=facts)])
                self.assertFalse(audit['passed'], audit)

    def test_delivered_representation_cannot_change_feature_fit_scope(self):
        saved = distribution()
        visible = copy.deepcopy(saved)
        # Match the real compactor: replace bulky metadata with its digest.
        metadata = visible['representation'].pop('fitted_transform_metadata')
        import json
        visible['representation']['fitted_transform_metadata_sha256'] = hashlib.sha256(
            json.dumps(metadata, sort_keys=True, ensure_ascii=False, default=str).encode()).hexdigest()
        self.assertTrue(self.audit([], [saved], [], [event([visible])])['passed'])
        visible['representation']['fitted_on'] = 'all_training_validation_and_test_features'
        audit = self.audit([], [saved], [], [event([visible])])
        self.assertFalse(audit['passed'], audit)

    def test_partial_exact_code_cannot_claim_complete_source_or_wrong_location(self):
        source = 'def transform(X):\r\n return X.copy()\r\n'
        page = {'available': True, 'code': source[:8], 'start_offset': 0, 'end_offset': 8,
            'source_reconstructed': False, 'source_sha256': hashlib.sha256(source.encode()).hexdigest(),
            'page_sha256': hashlib.sha256(source[:8].encode()).hexdigest(), 'source_characters': len(source),
            'total_lines': 2, 'start_line': 1, 'start_column': 0, 'truncated': True,
            'continuation': {'start_line': 1, 'start_column': 8}}
        record = {'candidate': {'feature_code': source}}
        self.assertTrue(adapter._code_page_valid(page, record))
        for change in ({'truncated': False, 'continuation': None}, {'start_line': 2},
                       {'source_characters': 8}, {'total_lines': 99},
                       {'continuation': {'start_line': 2, 'start_column': 0}}):
            with self.subTest(change=change):
                self.assertFalse(adapter._code_page_valid({**page, **change}, record))

    def test_whole_result_cache_cannot_invent_reused_fit_count(self):
        trials, results, fits = pair()
        replay = copy.deepcopy(results[0])
        replay.update(trial_id='research_001', cached_from='research_000', actual_model_fits=0,
            reused_model_fits=4, new_training_performed=False, evaluations_describe_cached_source_action=True)
        results.append(replay)
        self.assertTrue(self.audit(trials, results, fits)['passed'])
        replay['reused_model_fits'] = 999
        audit = self.audit(trials, results, fits)
        self.assertFalse(audit['passed'], audit)


if __name__ == '__main__':
    unittest.main()
