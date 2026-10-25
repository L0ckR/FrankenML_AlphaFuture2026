import copy
import hashlib
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

SOURCE = Path(__file__).with_name('audit_screening_effect.py')
spec = importlib.util.spec_from_file_location('screen_audit', SOURCE)
audit = importlib.util.module_from_spec(spec)
spec.loader.exec_module(audit)


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False), encoding='utf-8')


def file_sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


class Fixture:
    def __init__(self, root):
        self.root = root
        self.plan = {'attempt_count': 8, 'settings': {'seconds': 100}, 'schedule': [
            {'arm': arm, 'case': case, 'seed': 3} for arm in ('baseline_v24', 'subset_v25')
            for case in ('a', 'b', 'c', 'd')]}
        save(root/'comparison_plan.json', self.plan)

    def seal(self, failed=None):
        receipts = {}
        plan_sha = file_sha(self.root/'comparison_plan.json')
        for job in self.plan['schedule']:
            key = job['arm']+'/'+job['case']
            folder = self.root/'runs'/key
            artifacts = {str(path.relative_to(folder)): file_sha(path) for path in folder.rglob('*')
                         if path.is_file() and path.suffix in ('.json', '.jsonl') and path.name != 'harness_receipt.json'}
            receipt = {'completed': True, 'job': job, 'plan_sha256': plan_sha,
                       'passed': key != failed, 'failure_retained': key == failed,
                       'checks': {'execution': key != failed}, 'artifact_sha256': artifacts}
            save(folder/'harness_receipt.json', receipt)
            receipts[key] = file_sha(folder/'harness_receipt.json')
        save(self.root/'evaluation_started.json', {'plan_sha256': plan_sha,
             'all_eight_attempts_completed_before_labels': True, 'receipt_sha256': receipts})
        comparison = {'attempt_count': 8, 'plan_sha256': plan_sha,
             'all_eight_attempts_completed_before_labels': True, 'cases': []}
        for case in ('a', 'b', 'c', 'd'):
            comparison['cases'].append({'case': case, 'metric': 'rmse', 'scope': 'synthetic',
                'arms': {arm: {'receipt_sha256': receipts[arm+'/'+case], 'passed': arm+'/'+case != failed,
                               'outer_metrics': {'rmse': 2.0}} for arm in ('baseline_v24', 'subset_v25')},
                'assigned_live_comparison': {'available': True, 'quality_gain': 0.0, 'outcome': 'tie'}})
        save(self.root/'comparison.json', comparison)

    def screening(self):
        directory = self.root/'runs/subset_v25/a/task'
        work = directory/'frankenml_runs/synthetic'
        base = {'family': 'linear', 'params': {'alpha': 1}}
        recipes = [base, {'family': 'linear', 'params': {'alpha': 2}}, {'family': 'linear', 'params': {'alpha': 3}}]
        trials = [{'trial_id': 'base', 'purpose': 'primary_search', 'status': 'ok', 'origin': 'builtin', 'candidate': base},
                  {'trial_id': 'full_1', 'purpose': 'primary_search', 'status': 'ok', 'origin': 'llm',
                   'candidate': {**recipes[2], 'parent_id': 'base'}, 'training_completed': True}]
        fits, screens = [], []
        for k in range(2):
            identity = f'screen_{k:04d}'
            observations = []
            for rung in range(2):
                base_id = f'screen_0000_screen_{rung}_baseline'
                candidate_id = f'{identity}_screen_{rung}_candidate'
                for role, fit_id, recipe in [('baseline', base_id, base), ('candidate', candidate_id, recipes[k+1])]:
                    if role == 'baseline' and k:
                        continue
                    fits.append({'trial_id': fit_id, 'effective_config': recipe, 'status': 'ok',
                        'training_completed': True, 'publication_authorized': False, 'elapsed_seconds': 1.,
                        'purpose': 'hypothesis_screening', 'actual_training_rows': 200*(rung+1)})
                observations.append({'rung_id': f'screen_{rung}', 'train_rows': 200*(rung+1), 'full_fidelity': False,
                    'baseline_fit_id': base_id, 'candidate_fit_id': candidate_id, 'baseline_cached': bool(k),
                    'baseline_identity': {'recipe_sha256': audit.digest(base)},
                    'candidate_identity': {'recipe_sha256': audit.digest(recipes[k+1])},
                    'evidence': {'available': True, 'utility_gain': -1., 'uncertain': False}})
            screens.append({'trial_id': identity, 'candidate_family': 'linear', 'candidate_sha256': audit.digest(recipes[k+1]),
                'status': 'ok', 'reason': 'synthetic', 'action': 'stop_screening' if k == 0 else 'promote_full',
                'physical_fit_attempts': 4 if k == 0 else 2, 'elapsed_seconds': 5. if k == 0 else 3.,
                'observations': observations, **({'full_trial_id': 'full_1', 'full_training_status': 'ok',
                    'full_training_completed': True} if k else {})})
        members = [{'trial_id': 'full_1', 'weight': 1.}]
        report = {'run_directory': str(work), 'status': 'completed', 'engine_wall_seconds': 100.,
                  'selection': {'members': members}, 'submission_provenance': {'members': members},
                  'secondary_fit_budget': {'actual': 4}, 'screening': {'enabled': True}}
        save(directory/'frankenml_report.json', report)
        for name, value in [('trials.json', trials), ('screen_trials.json', fits),
                            ('screening_results.json', screens), ('refits.json', []),
                            ('research_results.json', [{'trial_id': 'screen_0000', 'tool': 'screen_hypothesis'}]),
                            ('screening_plan.json', {'available': True, 'unit_kind': 'group_duplicate_components'})]:
            save(work/name, value)
        return work


class AuditTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.fixture = Fixture(self.root)

    def tearDown(self):
        self.tmp.cleanup()

    def test_seven_receipts_prevent_opening_any_comparison_or_attempt_report(self):
        self.fixture.seal()
        (self.root/'runs/subset_v25/d/harness_receipt.json').unlink()
        reader = audit.Reader(self.root)
        with self.assertRaisesRegex(audit.AuditError, 'All eight'):
            audit.barrier(reader)
        self.assertEqual(set(reader.hashes), {'comparison_plan.json'})

    def test_incomplete_receipt_prevents_evaluation_marker_read(self):
        self.fixture.seal()
        path = self.root/'runs/subset_v25/d/harness_receipt.json'
        row = json.loads(path.read_text());row['completed'] = False;save(path, row)
        reader = audit.Reader(self.root)
        with self.assertRaisesRegex(audit.AuditError, 'Incomplete'):
            audit.barrier(reader)
        self.assertNotIn('evaluation_started.json', reader.hashes)
        self.assertNotIn('comparison.json', reader.hashes)

    def test_ninth_unregistered_receipt_rejected_before_comparison_read(self):
        self.fixture.seal()
        save(self.root/'runs/subset_v25/extra/harness_receipt.json', {'completed': True})
        reader = audit.Reader(self.root)
        with self.assertRaisesRegex(audit.AuditError, 'Unexpected'):
            audit.barrier(reader)
        self.assertNotIn('comparison.json', reader.hashes)

    def test_comparison_or_marker_tamper_fails_closed(self):
        for filename in ('evaluation_started.json', 'comparison.json'):
            self.fixture.seal()
            path = self.root/filename
            row = json.loads(path.read_text());row['plan_sha256'] = 'wrong';save(path, row)
            with self.assertRaises(audit.AuditError):
                audit.build_audit(self.root)

    def test_failed_completed_attempt_is_retained_not_zero_work_or_win(self):
        self.fixture.seal(failed='subset_v25/a')
        result = audit.build_audit(self.root)
        self.assertEqual(len(result['runs']), 8)
        row = result['runs']['subset_v25/a']
        self.assertFalse(row['technical_pass'])
        self.assertFalse(row['available'])
        self.assertEqual(row['reason'], 'completed_attempt_has_no_report')
        self.assertNotIn('counts', row)
        self.assertTrue(result['data_access']['only_json_jsonl'])

    def test_physical_cached_costs_full_links_and_ancestry(self):
        self.fixture.screening();self.fixture.seal()
        row = audit.build_audit(self.root)['runs']['subset_v25/a']
        self.assertEqual(row['counts']['physical_fit_attempts'], 6)
        self.assertEqual(row['counts']['cached_baseline_uses'], 2)
        self.assertEqual(row['counts']['paired_rungs'], 4)
        self.assertEqual(row['timing']['screening_elapsed_seconds'], 8.)
        self.assertEqual(row['timing']['physical_screen_fit_seconds'], 6.)
        self.assertEqual(row['timing']['non_fit_overhead_estimate_seconds'], 2.)
        self.assertEqual(row['hypotheses'][1]['selected_full_descendants'], ['full_1'])
        self.assertTrue(row['screening_absent_from_primary_and_selection'])
        self.assertTrue(row['selected_members'][0]['ancestry']['contains_llm_origin'])
        self.assertEqual(row['issues'], [])
        self.assertFalse(row['receipt_json_artifact_binding']['hash_mismatches'])

    def test_illegal_low_fit_primary_selection_and_changed_metadata_detected(self):
        work = self.fixture.screening();self.fixture.seal()
        report_path = work.parents[1]/'frankenml_report.json'
        report = json.loads(report_path.read_text())
        report['selection']['members'] = [{'trial_id': 'screen_0000_screen_0_candidate', 'weight': 1.}]
        save(report_path, report)
        result = audit.build_audit(self.root)['runs']['subset_v25/a']
        self.assertIn('screen_fit_selected_or_published', result['issues'])
        self.assertIn('unbound_or_changed_completed_json_artifact', result['issues'])
        self.assertFalse(result['screening_absent_from_primary_and_selection'])

    def test_typed_delivered_citations_and_payload_hash_without_raw_text_output(self):
        fact = 'screen_0000:screening.rung.0.utility_gain'
        payload = {'research_results': [{'trial_id': 'screen_0000', 'screening': {'decision': 'stop_screening'}}],
                   'observed_facts': [{'fact_id': fact, 'value': -1.}]}
        wire_hash = hashlib.sha256(json.dumps(payload, ensure_ascii=False).encode()).hexdigest()
        events = [{'event': 'request_context', 'call': 1, 'payload': payload, 'payload_sha256': wire_hash},
                  {'event': 'proposals', 'accepted': [{'parent_id': 'base', 'evidence_audit': {'call': 1},
                     'evidence_claims': [{'fact_id': fact, 'value': -1.}, {'fact_id': fact, 'value': True}]}]}]
        result = audit.llm_delivery(events, {'screen_0000'})
        self.assertEqual(result['request_payload_hash_errors'], [])
        self.assertEqual(len(result['screening_delivery']['screen_0000']), 1)
        self.assertEqual([r['delivered_typed_value_matches'] for r in result['accepted_proposal_screening_citations']], [True, False])
        self.assertTrue(result['delivery_or_valid_citation_is_not_proof_of_sound_reasoning'])

    def test_never_reads_nonjson_or_outside_root_and_refuses_overwrite(self):
        reader = audit.Reader(self.root)
        for path in (self.root/'labels.npz', Path('/tmp/outside_study.json')):
            with self.assertRaises(audit.AuditError):
                reader.read(path)
        output = self.root/'existing.json';save(output, {'saved': True})
        with patch.object(audit, 'build_audit') as build:
            with self.assertRaisesRegex(audit.AuditError, 'no overwrite'):
                audit.main(['--study', str(self.root), '--output', str(output)])
        self.assertFalse(build.called)


if __name__ == '__main__':
    unittest.main()
