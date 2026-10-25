"""Final provider-wire tests with synthetic history; no API, model or external data."""
import copy
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
import time
import unittest
from unittest.mock import AsyncMock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from frankenml_evidence_memory import (compact_code_inspection, inspect_generated_code,
    research_memory_archive, sha256)
from frankenml_llm import Planner, compact_research_result, request_evidence_summary, sanitize_candidate
from frankenml_research import make_observed_facts


def records():
    history = []
    for i in range(12):
        score = .70 if i != 2 else .61
        history.append({'trial_id': 'trial_%02d' % i, 'status': 'ok', 'origin': 'llm' if i == 2 else 'builtin',
            'score': score, 'utility': score, 'split_hash': 'locked-development-split',
            'candidate': {'family': 'lightgbm', 'params': {'num_leaves': 31}, 'features': {
                'selected_columns': ['column_%04d' % k for k in range(300)]},
                'parent_id': 'trial_01' if i == 2 else None},
            'diagnostics': {'metric': 'macro_f1', 'per_class': [
                {'class_label': 'small class', 'class_index': 0, 'support': 17, 'f1': .2, 'precision': .3, 'recall': .15}]}})
    history[2]['candidate']['feature_code'] = 'def transform(X):\r\n    # Признак ' + 'x' * 2500 + '\r\n    return X.copy()\r\n'
    return history


def secondary(i, baseline='trial_01', gains=(-.02, .03)):
    return {'trial_id': 'research_%03d' % i, 'tool': 'validate_recipe_pair', 'status': 'ok',
        'action': {'trial_id': 'trial_02', 'baseline_trial_id': baseline,
            'acceptance_criterion': {'minimum_utility_gain': 0., 'require_all_folds': True}},
        'diagnostics': {'validation_audit': {'available': True, 'paired_folds': 2,
            'mean_utility_gain': sum(gains)/2, 'min_utility_gain': min(gains),
            'missing_or_failed_folds': 0, 'stability': 'mixed',
            'folds': [{'fold_id': 'fold_' + str(k), 'utility_gain': gain, 'candidate_status': 'ok', 'parent_status': 'ok'}
                      for k, gain in enumerate(gains)]}}}


def sdk_response(text):
    return {'choices': [{'message': {'content': text}, 'finish_reason': 'stop'}],
            'usage': {'prompt_tokens': 10, 'completion_tokens': 10}, 'model': 'synthetic'}


class EvidenceWireTests(unittest.TestCase):
    def test_audit_summary_binds_delivered_inspection_code_and_adverse_criterion(self):
        row = {'trial_id': 'inspect_1', 'tool': 'inspect_trial', 'status': 'ok',
               'diagnostics': {'validation_audit': {'paired_folds': 2,
                   'mean_utility_gain': .005, 'min_utility_gain': -.02, 'stability': 'mixed'}},
               'inspection': {'available': True, 'features': [{'feature': 'measurement', 'median': 2.}]},
               'generated_code': inspect_generated_code(records()[2], chars=30),
               'representation': {'transformer_fitted': True, 'fitted_on': 'primary_training_features_only'},
               'acceptance_criterion': {'minimum_utility_gain': 0., 'require_all_folds': True},
               'baseline_record_id': 'virtual_without_code', 'baseline_record_sha256': 'b' * 64,
               'candidate_record_sha256': 'c' * 64}
        adverse = {'trial_id': 'research_0', 'min_utility_gain': -.02,
                   'acceptance': {'evaluation': 'failed', 'machine_evaluated': True}, 'summary_only': True}
        payload = {'research_results': [row], 'research_memory': {'negative_secondary_comparisons': [adverse],
                   'visible_comparisons_with_fold_details_omitted': 1}}
        before = copy.deepcopy(payload)
        summary = request_evidence_summary(payload)
        self.assertEqual(summary['schema_version'], 4)
        self.assertEqual(summary['research_result_evidence'], [row])
        self.assertEqual(summary['research_memory']['negative_secondary_comparisons'], [adverse])
        summary['research_result_evidence'][0]['inspection']['features'][0]['median'] = 99.
        summary['research_result_evidence'][0]['diagnostics']['validation_audit']['min_utility_gain'] = 99.
        summary['research_memory']['negative_secondary_comparisons'][0]['acceptance']['evaluation'] = 'passed'
        self.assertEqual(payload, before)

    def test_final_review_wire_keeps_last_llm_negative_parent_delta_and_archive(self):
        for cap in (8000, 18000):
            with self.subTest(cap=cap), tempfile.TemporaryDirectory() as directory:
                h = records()
                # A later success with a different baseline cannot erase earlier mixed evidence.
                r = [secondary(i) for i in range(12)] + [secondary(12, 'other_baseline', (.2, .3))]
                original = copy.deepcopy((h, r))
                body_seen = []
                async def reply(body, timeout):
                    payload = json.loads(body['messages'][-1]['content'])
                    body_seen.append(payload)
                    req = payload['review_requirements']
                    facts = payload['observed_facts']
                    claims = []
                    for identity in req['reviewed_trial_ids'] + req['reviewed_research_ids']:
                        claims.append(next(f for f in facts if f['fact_id'].startswith(identity + ':')))
                    delta = next(f for f in facts if f['fact_id'] == 'trial_02:parent_comparison.utility_delta')
                    if delta not in claims:
                        claims.append(delta)
                    return sdk_response(json.dumps({'summary': 'Last direct LLM child underperformed; mixed folds remain unresolved.',
                        **{k: req[k] for k in ('reviewed_trial_ids', 'reviewed_research_ids')}, 'evidence_claims': claims}))
                env = {'FRANKEN_LLM_CONTEXT_CHARS': str(cap), 'OPENAI_API_KEY': 'synthetic',
                       'OPENAI_MODEL': 'synthetic', 'OPENAI_BASE_URL': 'https://example.invalid/v1'}
                with patch.dict(os.environ, env, clear=True):
                    planner = Planner({'task_type': 'classification', 'metric': 'macro_f1'}, Path(directory),
                                      time.monotonic() + 60, enabled=True, loop='adaptive')
                    with patch.object(planner, '_sdk_chat', side_effect=reply):
                        outcome = planner.review({'columns': ['column_' + str(k) for k in range(200)]}, h, h[-2:], 30, r)
                self.assertEqual(outcome['status'], 'accepted')
                self.assertEqual((h, r), original)
                payload = body_seen[0]
                self.assertLessEqual(len(json.dumps(payload, ensure_ascii=False)), cap)
                self.assertIn('No new experiments', payload['request'])
                memory = payload['research_memory']
                comparison = memory['latest_llm_parent_comparison']
                self.assertEqual(comparison['parent_score'], .7)
                self.assertAlmostEqual(comparison['utility_delta'], -.09)
                self.assertEqual(memory['adverse_comparisons_total'], 12)
                self.assertEqual(memory['adverse_comparisons_visible'] + memory['omitted_adverse']['count'], 12)
                self.assertEqual(memory['all_adverse_comparisons_visible'], memory['omitted_adverse']['count'] == 0)
                archive = json.loads((Path(directory) / memory['archive_file']).read_text())
                self.assertEqual(memory['archive_sha256'], sha256(archive))
                self.assertEqual(len(archive['secondary_comparisons']), 13)
                self.assertEqual(archive['secondary_comparisons'][0]['acceptance']['evaluation'], 'failed')
                self.assertEqual(archive['secondary_comparisons'][-1]['acceptance']['evaluation'], 'passed')
                self.assertIn('trial_02', payload['review_requirements']['reviewed_trial_ids'])

    def test_inspection_actual_planner_wire_preserves_exact_source_page_and_numeric_evidence(self):
        for cap in (8000, 18000):
            with self.subTest(cap=cap), tempfile.TemporaryDirectory() as directory:
                h = records()
                source = h[2]['candidate']['feature_code']
                page = inspect_generated_code(h[2], start_line=2, start_column=4)
                inspected = {'trial_id': 'inspect_latest', 'tool': 'inspect_trial', 'status': 'ok',
                    'retrieved_trial_id': 'trial_02', 'experiment': h[2], 'generated_code': page}
                with patch.dict(os.environ, {'FRANKEN_LLM_CONTEXT_CHARS': str(cap), 'OPENAI_API_KEY': 'synthetic',
                    'OPENAI_MODEL': 'synthetic', 'OPENAI_BASE_URL': 'https://example.invalid/v1'}, clear=True):
                    p = Planner({'task_type': 'classification', 'metric': 'macro_f1'}, Path(directory),
                                time.monotonic() + 60, enabled=True, loop='adaptive')
                    payload = p._compact_payload({}, h, h[-2:], 30., {'research_results': [secondary(0), inspected]})
                    with patch.object(p, '_sdk_chat', new=AsyncMock(return_value=sdk_response('{"candidates":[]}'))) as sdk:
                        p._chat('planner', payload, remaining_seconds=30)
                    wire = json.loads(sdk.call_args.args[0]['messages'][-1]['content'])
                self.assertLessEqual(len(json.dumps(wire, ensure_ascii=False)), cap)
                got = wire['research_results'][-1]
                code = got['generated_code']
                self.assertTrue(code['available'])
                self.assertEqual(code['code'], source[code['start_offset']:code['end_offset']])
                self.assertEqual(code['source_sha256'], hashlib.sha256(source.encode()).hexdigest())
                self.assertEqual(code['page_sha256'], hashlib.sha256(code['code'].encode()).hexdigest())
                self.assertTrue(code['truncated'])
                self.assertIsNotNone(code['continuation'])
                self.assertEqual(got['experiment']['diagnostics']['weakest_classes'][0]['support'], 17)
                exact = got['experiment']
                self.assertTrue(exact.get('recipe_complete') or exact.get('recipe_missing'))

    def test_code_repacking_continues_crlf_and_long_lines_exactly(self):
        row = records()[2]
        source = row['candidate']['feature_code']
        code, cursor = '', {'start_line': 1, 'start_column': 0}
        for _ in range(50):
            page = inspect_generated_code(row, max_lines=40, chars=1600, start_line=cursor['start_line'], start_column=cursor['start_column'])
            tiny = compact_code_inspection(page, maximum=950)
            self.assertLessEqual(len(json.dumps(tiny, ensure_ascii=False)), 950)
            self.assertTrue(tiny['available'])
            self.assertTrue(tiny['code'])
            code += tiny['code']
            cursor = tiny['continuation']
            if cursor is None:
                break
        self.assertIsNone(cursor)
        self.assertEqual(code, source)

    def test_compactor_delivers_column_inspection_and_explicit_omission(self):
        report = {'available': True, 'labels_used': False, 'quality_estimated': False,
            'features': [{'feature': 'a', 'kind': 'numeric', 'quantile_levels': [.5],
                'splits': {'train': {'rows': 10, 'finite': 10, 'quantiles': [3.]}}}]}
        result = compact_research_result({'trial_id': 'inspect_data_0', 'tool': 'inspect_data', 'status': 'ok', 'inspection': report})
        self.assertEqual(result['inspection']['features'][0]['splits']['train']['quantiles'], [3.])
        self.assertIn('inspection', result)

    def test_sanitizer_rejects_invalid_fitted_settings_before_runtime(self):
        raw = {'family': 'lightgbm', 'params': {}, 'features': {'fitted_transforms': False}}
        self.assertIsNone(sanitize_candidate(raw))
        raw['features']['fitted_transforms'] = None
        self.assertNotIn('fitted_transforms', sanitize_candidate(raw)['features'])

    def test_combined_failure_code_and_negative_history_cannot_escape_cap(self):
        h = records()
        h.append({'trial_id': 'latest_failure', 'status': 'error', 'origin': 'llm',
            'candidate': {'family': 'lightgbm', 'params': {'max_depth': 'bad'}, 'parent_id': 'trial_02'},
            'error': 'ValueError: invalid setting', 'failure': {'category': 'worker_execution'}})
        r = [secondary(i) for i in range(20)] + [{'trial_id': 'inspect_latest', 'tool': 'inspect_trial',
            'status': 'ok', 'retrieved_trial_id': 'trial_02', 'experiment': h[2], 'generated_code': inspect_generated_code(h[2])}]
        with tempfile.TemporaryDirectory() as directory, patch.dict(os.environ, {'FRANKEN_LLM_CONTEXT_CHARS': '8000'}, clear=True):
            p = Planner({'task_type': 'classification', 'metric': 'macro_f1'}, Path(directory),
                        time.monotonic() + 60, enabled=False, loop='adaptive')
            payload = p._compact_payload({}, h, h[-3:-1], 30., {'research_results': r})
        self.assertLessEqual(len(json.dumps(payload, ensure_ascii=False)), 8000)
        self.assertEqual(payload['latest_execution_failure']['trial_id'], 'latest_failure')
        self.assertEqual(payload['research_memory']['latest_llm_parent_comparison']['status'], 'error')
        self.assertIsNone(payload['research_memory']['latest_llm_parent_comparison']['utility_delta'])
        self.assertEqual(payload['research_memory']['omitted_adverse']['count'], 19)
        summary = payload['research_memory']['negative_secondary_comparisons'][0]
        self.assertTrue(summary['summary_only'])
        self.assertTrue(summary['fold_details_in_archive'])
        self.assertEqual(summary['min_utility_gain'], -.02)
        self.assertEqual(summary['acceptance']['evaluation'], 'failed')
        self.assertTrue(payload['research_results'][-1]['generated_code']['available'])

    def test_existing_corrupt_archive_is_not_reported_persisted(self):
        h, r = records(), [secondary(0)]
        with tempfile.TemporaryDirectory() as directory, patch.dict(os.environ, {}, clear=True):
            p = Planner({'task_type': 'classification', 'metric': 'macro_f1'}, Path(directory),
                        time.monotonic() + 60, enabled=False, loop='adaptive')
            archive_name = 'research_memory_' + sha256(research_memory_archive(h, r)) + '.json'
            path = Path(directory) / archive_name
            path.write_text('{corrupted')
            payload = p._compact_payload({}, h, h[-2:], 30., {'research_results': r})
            self.assertFalse(payload['research_memory']['archive_persisted'])
            self.assertEqual(path.read_text(), '{corrupted')

    def test_virtual_ablation_baseline_keeps_distinct_provenance(self):
        result = secondary(0)
        result.update(tool='ablate_feature_code', baseline_record_id='research_000_without_code',
                      baseline_source_kind='generated_code_removed_from_locked_candidate',
                      candidate_record_sha256='c' * 64, baseline_record_sha256='b' * 64)
        archive = research_memory_archive(records(), [result])
        row = archive['secondary_comparisons'][0]
        self.assertEqual(row['baseline_trial_id'], 'research_000_without_code')
        self.assertEqual(row['baseline_source_kind'], result['baseline_source_kind'])
        self.assertEqual(row['baseline_record_sha256'], 'b' * 64)

    def test_toolkit_flag_controls_actual_wire_and_fitted_proposals(self):
        for enabled in (False, True):
            with self.subTest(enabled=enabled), tempfile.TemporaryDirectory() as directory:
                h = records()
                r = [{'trial_id': 'inspect_latest', 'tool': 'inspect_trial', 'status': 'ok',
                      'experiment': h[2], 'generated_code': inspect_generated_code(h[2])}]
                env = {'FRANKEN_LLM_TOOLKIT': str(int(enabled)), 'FRANKEN_LLM_CONTEXT_CHARS': '8000',
                    'OPENAI_API_KEY': 'synthetic', 'OPENAI_MODEL': 'synthetic', 'OPENAI_BASE_URL': 'https://example.invalid/v1'}
                with patch.dict(os.environ, env, clear=True):
                    p = Planner({'task_type': 'classification', 'metric': 'macro_f1'}, Path(directory),
                                time.monotonic() + 60, enabled=True, loop='adaptive')
                    payload = p._compact_payload({}, h, h[-2:], 30., {'research_results': r})
                    with patch.object(p, '_sdk_chat', new=AsyncMock(return_value=sdk_response('{"candidates":[]}'))) as sdk:
                        p._chat('planner', payload, remaining_seconds=30)
                    body = sdk.call_args.args[0]
                    wire = json.loads(body['messages'][-1]['content'])
                    contract = body['messages'][0]['content'].split('Output contract for this role:')[-1]
                    fitted = sanitize_candidate({'family': 'lightgbm', 'features': {'fitted_transforms': {
                        'numeric': [{'kind': 'quantile_uniform', 'column': 'x'}]}}})
                self.assertEqual(p.summary()['toolkit_enabled'], enabled)
                self.assertEqual('research_memory' in wire, enabled)
                self.assertEqual('generated_code' in wire['research_results'][-1], enabled)
                self.assertEqual('ablate_feature_code' in contract, enabled)
                self.assertEqual('inspect_data' in contract, enabled)
                self.assertEqual(fitted is not None, enabled)
                self.assertIn('validate_recipe_pair', contract)
                self.assertIn('inspect_trial', contract)
                self.assertEqual(bool(list(Path(directory).glob('research_memory_*.json'))), enabled)

    def test_required_review_evidence_without_facts_is_not_accepted(self):
        h = records()
        with tempfile.TemporaryDirectory() as directory, patch.dict(os.environ, {}, clear=True):
            p = Planner({'task_type': 'classification', 'metric': 'macro_f1'}, Path(directory),
                        time.monotonic() + 60, enabled=False, loop='adaptive')
            def reply(purpose, payload, **kwargs):
                return {'summary': 'No observed fact available.', **{k: payload['review_requirements'][k]
                    for k in ('reviewed_trial_ids', 'reviewed_research_ids')}, 'evidence_claims': []}
            with patch('frankenml_llm.make_observed_facts', return_value=[]), patch.object(p, '_chat', side_effect=reply):
                outcome = p.review({}, h, h[-2:], 30., [])
        self.assertEqual(outcome['status'], 'rejected_evidence')
        self.assertFalse(outcome['required_recent_evidence_covered'])
        self.assertIn('trial_02', outcome['required_evidence_unavailable'])

    def test_final_wire_combined_pressure_retains_failed_status_and_adverse_numbers(self):
        h = records()
        h.append({'trial_id': 'bad', 'status': 'error', 'origin': 'llm',
            'candidate': {'family': 'lightgbm', 'params': {'max_depth': 'bad'}, 'parent_id': 'trial_02'},
            'error': 'ValueError: invalid setting', 'failure': {'category': 'worker_execution'}})
        r = [secondary(i) for i in range(20)] + [{'trial_id': 'inspect_latest', 'tool': 'inspect_trial',
            'status': 'ok', 'retrieved_trial_id': 'trial_02', 'experiment': h[2], 'generated_code': inspect_generated_code(h[2])}]
        captured = []
        async def reply(body, timeout):
            wire = json.loads(body['messages'][-1]['content'])
            captured.append(wire)
            req = wire['review_requirements']
            claims = [next(f for f in wire['observed_facts'] if f['fact_id'] == identity + ':status')
                      for identity in req['reviewed_trial_ids'] + req['reviewed_research_ids']]
            return sdk_response(json.dumps({'summary': 'Execution failed; recent inspection succeeded; mixed secondary evidence remains.',
                **{k: req[k] for k in ('reviewed_trial_ids', 'reviewed_research_ids')}, 'evidence_claims': claims}))
        with tempfile.TemporaryDirectory() as directory, patch.dict(os.environ, {'FRANKEN_LLM_CONTEXT_CHARS': '8000',
            'OPENAI_API_KEY': 'synthetic', 'OPENAI_MODEL': 'synthetic', 'OPENAI_BASE_URL': 'https://example.invalid/v1'}, clear=True):
            p = Planner({'task_type': 'classification', 'metric': 'macro_f1'}, Path(directory),
                        time.monotonic() + 60, enabled=True, loop='adaptive')
            with patch.object(p, '_sdk_chat', side_effect=reply):
                outcome = p.review({}, h, h[-3:-1], 30., r)
        self.assertEqual(outcome['status'], 'accepted')
        wire = captured[0]
        self.assertLessEqual(len(json.dumps(wire, ensure_ascii=False)), 8000)
        facts = {f['fact_id']: f['value'] for f in wire['observed_facts']}
        self.assertEqual(facts['bad:status'], 'error')
        self.assertEqual(facts['inspect_latest:status'], 'ok')
        self.assertEqual(facts['research_019:validation_audit.min_utility_gain'], -.02)
        summary = wire['research_memory']['negative_secondary_comparisons'][0]
        self.assertTrue(summary['summary_only'])
        self.assertTrue(summary['fold_details_in_archive'])


if __name__ == '__main__':
    unittest.main()
