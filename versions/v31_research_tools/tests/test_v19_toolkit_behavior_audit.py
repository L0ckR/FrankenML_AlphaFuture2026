"""Synthetic saved JSON only; no models, APIs, real benchmark inputs or labels."""
import copy
from contextlib import redirect_stdout
import importlib.util
import io
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

SCRIPT = Path(__file__).resolve().parents[1] / 'scripts/audit_v19_toolkit_behavior.py'
spec = importlib.util.spec_from_file_location('v19_behavior_test', SCRIPT)
audit = importlib.util.module_from_spec(spec); spec.loader.exec_module(audit)


def put(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value) + '\n')


def comparison(identifier='research_000', gains=(-.03, .01), planned=2):
    return {'trial_id': identifier, 'tool': 'ablate_feature_code', 'status': 'ok',
        'action': {'tool': 'ablate_feature_code', 'trial_id': 'child'}, 'evidence_audit': {'call': 2},
        'acceptance_criterion': {'minimum_utility_gain': 0., 'require_all_folds': True},
        'validation_plan': {'folds_created': planned},
        'diagnostics': {'validation_audit': {'available': True, 'paired_folds': len(gains),
            'mean_utility_gain': sum(gains) / len(gains), 'min_utility_gain': min(gains),
            'folds': [{'fold_id': f'f{i}', 'utility_gain': gain, 'candidate_status': 'ok', 'parent_status': 'ok'}
                      for i, gain in enumerate(gains)]}}}


class V19BehaviorAuditTests(unittest.TestCase):
    def test_criteria_pass_fail_inconclusive_and_no_prose_interpretation(self):
        self.assertEqual(audit.criterion(comparison())['state'], 'failed')
        self.assertEqual(audit.criterion(comparison(gains=(.01, .03)))['state'], 'passed')
        self.assertEqual(audit.criterion(comparison(gains=(.01,), planned=2))['state'], 'inconclusive')
        row = comparison(); row['acceptance_criterion'] = None
        row['reason'] = 'A gain over zero would disprove this sentence.'
        self.assertEqual(audit.criterion(row)['state'], 'not_structured')
        row['acceptance_criterion'] = {'minimum_utility_gain': False, 'require_all_folds': True}
        self.assertEqual(audit.criterion(row)['state'], 'invalid_structured_criterion')
        row = comparison(gains=(.01,), planned=True)
        self.assertEqual(audit.criterion(row)['state'], 'inconclusive')

    def test_citations_distinguish_result_reference_from_contrary_numeric_evidence(self):
        contexts = [{'call': 3, 'payload': {'observed_facts': [
            {'fact_id': 'research_000:validation_audit.min_utility_gain', 'value': -.03},
            {'fact_id': 'research_000:validation_audit.mean_utility_gain', 'value': .01}]}}]
        responses = [{'call': 3, 'purpose': 'planner', 'parsed': {'candidates': [{'evidence_claims': [
            {'fact_id': 'research_000:validation_audit.mean_utility_gain', 'value': .01},
            {'fact_id': 'research_000:validation_audit.min_utility_gain', 'value': -.03},
            {'fact_id': 'unknown:score', 'value': 1}]}]}}]
        claims = audit.claim_checks(responses, contexts)
        self.assertEqual([c['scalar_value_matches'] for c in claims], [True, True, False])
        self.assertEqual([c['contrary_scalar_cited'] for c in claims], [False, True, False])
        result = audit.research_audit([comparison()], [], [], contexts, responses, claims)['results'][0]
        self.assertEqual(result['later_calls_citing_contrary_scalar'], [3])
        self.assertEqual(result['acceptance']['state'], 'failed')

    def test_physical_fits_cached_individual_and_full_action_replay_do_not_double_count(self):
        fit = {'trial_id': 'fit0', 'worker_started': True, 'training_completed': True, 'elapsed_seconds': 4,
            'effective_config': {'family': 'linear'}, 'split_hash': 'split', 'execution_settings': {'seed': 1}}
        first = comparison('research_000', (.1,), 1)
        first['evaluations'] = {'candidate': [{'fit_trial_id': 'fit0', 'fold_id': 'f0', 'cached_fit': False}]}
        second = copy.deepcopy(first); second['trial_id'] = 'research_001'
        second['evaluations']['candidate'][0]['cached_fit'] = True
        replay = copy.deepcopy(first); replay.update(trial_id='research_002', cached_from='research_000')
        result = audit.research_audit([first, second, replay], [fit], [], [], [], [])
        self.assertEqual(result['unique_physical_fit_ids'], 1)
        self.assertEqual(result['physical_fit_elapsed_seconds'], 4)
        self.assertEqual(result['cached_individual_fit_references'], 1)
        self.assertEqual(result['source_action_replay_fold_references'], 1)
        self.assertEqual(result['logical_fold_references'], 3)

    def test_physical_retraining_duplicates_require_complete_execution_identity(self):
        shared = {'effective_config': {'family': 'linear'}, 'split_hash': 's', 'execution_settings': {'seed': 2, 'time_cap_seconds': 30}}
        result = audit.research_audit([], [{'trial_id': 'a', **shared}, {'trial_id': 'b', **shared}, {'trial_id': 'missing'}], [], [], [], [])
        self.assertEqual(list(result['physical_execution_duplicates'].values()), [2])
        self.assertEqual(result['physical_execution_identity_missing'], 1)

    def test_parent_override_retains_code_without_raw_code_but_removal_does_not(self):
        code = 'def transform(X):\n    return X.copy()\n'
        sha = audit.text_hash(code)
        retained = {'id': 'keep', 'family': 'linear', 'parent_id': 'child', 'feature_code': code,
            'effective_config': {'family': 'linear', 'feature_code_sha256': sha}, 'evidence_audit': {'call': 3}}
        removed = {'id': 'remove', 'family': 'linear', 'parent_id': 'keep_trial',
            'effective_config': {'family': 'linear'}, 'evidence_audit': {'call': 4}}
        result = comparison(); result['candidate_recipe'] = {'feature_code': code}
        llm = [{'event': 'proposals', 'accepted': [retained]}, {'event': 'proposals', 'accepted': [removed]}]
        responses = [{'call': 3, 'parsed': {'candidates': [{'parent_id': 'child', 'overrides': {'params': {'alpha': 2}}}]}},
            {'call': 4, 'parsed': {'candidates': [{'parent_id': 'keep_trial', 'overrides': {'feature_code': None}}]}}]
        trials = [{'trial_id': 'keep_trial', 'candidate': retained, 'effective_config': retained['effective_config'],
            'feature_code_sha256': sha, 'feature_applied': True, 'worker_started': True, 'training_completed': True, 'status': 'ok'},
            {'trial_id': 'remove_trial', 'candidate': removed, 'effective_config': removed['effective_config'],
             'feature_applied': False, 'worker_started': True, 'training_completed': True, 'status': 'ok'}]
        row = audit.research_audit([result], [], llm, [], responses, [], trials)['results'][0]
        self.assertEqual(row['later_proposals_retaining_ablated_code'], [])
        self.assertEqual(row['acceptance']['state'], 'failed')
        follow = row['ablated_code_followup']
        self.assertEqual(follow['accepted_retaining_with_later_proposal_call_count'], 1)
        self.assertEqual(follow['executed_retaining_with_later_proposal_call_count'], 1)
        self.assertEqual([r['retains_ablated_code'] for r in follow['executed_descendants']], [True, False])
        self.assertEqual(follow['accepted_descendants'][1]['saved_parent_path'], ['keep_trial', 'child'])
        self.assertFalse(follow['accepted_descendants'][0]['proposal_call_cites_contrary_scalar'])

    def test_unknown_or_conflicting_call_does_not_count_as_later_and_no_invented_parent(self):
        code = 'synthetic private code'; sha = audit.text_hash(code)
        effective = {'family': 'linear', 'feature_code_sha256': sha}
        candidate = {'id': 'known', 'family': 'linear', 'parent_id': 'child', 'feature_code': code, 'effective_config': effective}
        result = comparison(); result['candidate_recipe'] = {'feature_code': code}
        llm = [{'event': 'response', 'call': 8}, {'event': 'proposals', 'accepted': [candidate]}]
        trial = {'trial_id': 't1', 'candidate': candidate, 'effective_config': effective,
                 'worker_started': True, 'feature_applied': True, 'training_completed': True}
        unrelated = {**candidate, 'id': 'unrelated', 'parent_id': 'not_saved', 'evidence_audit': {'call': 9}, 'reference_ids': ['child']}
        follow = audit.ablation_followup(result, llm, [trial, {'trial_id': 'not_a_descendant', 'candidate': unrelated}])
        self.assertIsNone(follow['accepted_descendants'][0]['proposal_after_research_initiating_call'])
        self.assertEqual(follow['unknown_proposal_call_trial_count'], 1)
        self.assertEqual(follow['executed_retaining_with_later_proposal_call_count'], 0)
        self.assertEqual(len(follow['trial_descendants']), 1)
        candidate['evidence_audit'] = {'call': 3}
        trial['evidence_audit'] = {'call': 4}
        follow = audit.ablation_followup(result, llm, [trial])
        self.assertIsNone(follow['trial_descendants'][0]['proposal_call'])
        self.assertEqual(follow['executed_retaining_with_later_proposal_call_count'], 0)

    def test_call_link_requires_unique_exact_accepted_recipe_and_execution_requires_worker(self):
        code = 'synthetic code'; sha = audit.text_hash(code)
        effective = {'family': 'linear', 'feature_code_sha256': sha}
        accepted = {'id': 'a', 'family': 'linear', 'parent_id': 'child', 'feature_code': code,
            'effective_config': effective, 'evidence_audit': {'call': 3}}
        candidate = {k: v for k, v in accepted.items() if k != 'evidence_audit'}
        result = comparison(gains=(.1, .2)); result['candidate_recipe'] = {'feature_code': code}
        llm = [{'event': 'proposals', 'accepted': [accepted]}]
        trial = {'trial_id': 't', 'candidate': candidate, 'effective_config': effective,
                 'worker_started': False, 'feature_applied': True, 'status': 'failed'}
        follow = audit.ablation_followup(result, llm, [trial])
        self.assertEqual(follow['acceptance_state'], 'passed')
        self.assertEqual(follow['trial_descendants'][0]['proposal_call_linkage'], 'unique_exact_accepted_candidate')
        self.assertEqual(follow['executed_descendants'], [])
        self.assertEqual(follow['executed_retaining_with_later_proposal_call_count'], 0)
        accepted['effective_config'] = {**effective, 'params': {'min_samples_leaf': 1}}
        trial['effective_config'] = {**effective, 'params': {'min_samples_leaf': 1.0}}
        follow = audit.ablation_followup(result, llm, [trial])
        self.assertIsNone(follow['trial_descendants'][0]['proposal_call'])
        accepted['effective_config'] = effective; trial['effective_config'] = effective
        duplicate = copy.deepcopy(accepted); duplicate['evidence_audit']['call'] = 5
        llm.append({'event': 'proposals', 'accepted': [duplicate]})
        follow = audit.ablation_followup(result, llm, [trial])
        self.assertIsNone(follow['trial_descendants'][0]['proposal_call'])

    def test_effective_code_conflict_pending_request_and_explicit_raw_hash_are_distinct(self):
        code = 'synthetic code'; sha = audit.text_hash(code)
        result = comparison(); result['candidate_recipe'] = {'feature_code': code}
        candidates = [
            {'id': 'conflict', 'family': 'linear', 'parent_id': 'child', 'feature_code': code,
             'effective_config': {'family': 'linear'}, 'evidence_audit': {'call': 3}},
            {'id': 'pending', 'family': 'linear', 'parent_id': 'child', 'feature_request': 'new code',
             'evidence_audit': {'call': 4}}]
        responses = [{'call': 3, 'parsed': {'candidates': [{'parent_id': 'child', 'feature_code_sha256': sha}]}}]
        row = audit.research_audit([result], [], [{'event': 'proposals', 'accepted': candidates}], [], responses, [])['results'][0]
        self.assertEqual(len(row['later_proposals_retaining_ablated_code']), 1)
        follow = row['ablated_code_followup']
        self.assertEqual([r['code_evidence'] for r in follow['accepted_descendants']],
                         ['conflicting_code_evidence', 'unresolved_feature_request'])
        self.assertEqual([r['retains_ablated_code'] for r in follow['accepted_descendants']], [None, None])
        self.assertEqual(follow['accepted_retaining_with_later_proposal_call_count'], 0)

    def test_builtin_later_execution_with_inherited_call_is_not_execution_chronology(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); self.fixture(root, complete=True)
            work = root / 'arms/toolkit_on/runs/adaptive/synthetic_case/task/frankenml_runs/run0'
            code = 'synthetic code'; sha = audit.text_hash(code)
            candidate = {'id': 'builtin_mutation', 'family': 'linear', 'origin': 'builtin',
                'parent_id': 'child', 'feature_code': code, 'evidence_audit': {'call': 1}}
            trial = {'trial_id': 'late_builtin', 'candidate': candidate, 'origin': 'builtin',
                'evidence_audit': {'call': 1}, 'effective_config': {'family': 'linear', 'feature_code_sha256': sha},
                'worker_started': True, 'training_completed': True, 'feature_applied': True, 'status': 'ok'}
            result = comparison(); result['candidate_recipe'] = {'feature_code': code}
            put(work / 'research_results.json', [result]); put(work / 'trials.json', [trial])
            events = [{'event': 'research_action_complete', 'trial_id': 'research_000', 'elapsed_seconds': 20},
                      {'event': 'trial_complete', 'trial_id': 'late_builtin', 'elapsed_seconds': 30}]
            (work / 'events.jsonl').write_text(''.join(json.dumps(e) + '\n' for e in events))
            follow = audit.audit_run(root, 'synthetic_case', 'toolkit_on')['research']['results'][0]['ablated_code_followup']
            row = follow['trial_descendants'][0]
            self.assertEqual(row['proposal_call'], 1)
            self.assertTrue(row['proposal_call_source_is_inherited'])
            self.assertIsNone(row['proposal_after_research_initiating_call'])
            self.assertIsNone(row['proposal_call_cites_result'])
            self.assertIsNone(row['execution_after_research'])
            self.assertEqual(row['execution_chronology'], 'not_reconstructed')
            self.assertEqual(follow['executed_retaining_total_count'], 1)
            self.assertEqual(follow['executed_retaining_with_later_proposal_call_count'], 0)
            self.assertEqual(follow['executed_retaining_execution_chronology_unknown_count'], 1)
            self.assertEqual(follow['unknown_proposal_order_trial_count'], 1)
            self.assertNotIn('later_executed_retaining_count', follow)

    def test_transform_removed_by_selected_child_is_ancestry_not_direct_effect(self):
        config = {'numeric': [{'column': 'x', 'kind': 'winsorize'}], 'groups': []}
        parent = {'trial_id': 'a', 'candidate': {'features': {'fitted_transforms': config}}, 'status': 'ok', 'training_completed': True,
            'metadata': {'features': {'fitted_transforms': {'retained_output_columns': ['derived']}}}}
        child = {'trial_id': 'b', 'candidate': {'features': {}, 'parent_id': 'a'}, 'status': 'ok', 'training_completed': True}
        result = audit.fitted_audit([parent, child], [], {'members': [{'trial_id': 'b', 'weight': 1.}]}, [], [])
        self.assertEqual(result['selected_direct_weight'], 0)
        self.assertEqual(result['selected_ancestry_weight'], 1)
        self.assertEqual(result['worker_metadata_confirmed'], 1)
        self.assertFalse(result['causal_contribution_established'])

    def test_memory_omission_is_explicit_and_final_review_uses_its_own_archive(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); reader = audit.Evidence(root)
            rows = [comparison('research_000'), comparison('research_001')]
            archive = {'secondary_comparisons': [{'trial_id': r['trial_id'], 'contains_negative_gain': True} for r in rows]}
            sha = audit.base.digest(archive); name = 'research_memory_' + sha + '.json'; put(root / name, archive)
            memory = {'archive_file': name, 'archive_sha256': sha, 'archive_persisted': True,
                'adverse_comparisons_total': 2, 'adverse_comparisons_visible': 1, 'all_adverse_comparisons_visible': False,
                'negative_secondary_comparisons': [{'trial_id': 'research_001'}], 'omitted_adverse': {'count': 1, 'identity_sha256': 'a' * 64}}
            contexts = [{'call': 4, 'purpose': 'review', 'payload': {'research_memory': memory}}]
            result = audit.context_memory(contexts, reader, root, rows)['final_review']
            self.assertEqual(result['integrity'], 'observed_pass')
            self.assertEqual(result['declared_omitted_count'], 1)
            self.assertFalse(result['all_adverse_claimed_visible'])
            memory['all_adverse_comparisons_visible'] = True
            self.assertEqual(audit.context_memory(contexts, reader, root, rows)['final_review']['integrity'], 'observed_violation')

    def test_reader_rejects_arrays_tables_models_and_external_json_symlinks(self):
        with tempfile.TemporaryDirectory() as tmp, tempfile.TemporaryDirectory() as outside:
            root = Path(tmp); reader = audit.Evidence(root)
            for filename in ('labels.npz', 'submission.csv', 'model.pkl'):
                with self.assertRaises(ValueError): reader.read(root / filename)
            external = Path(outside) / 'evidence.json'; put(external, {})
            (root / 'linked.json').symlink_to(external)
            with self.assertRaises(ValueError): reader.read(root / 'linked.json')

    def fixture(self, root, complete=False):
        put(root / 'comparison_plan.json', {'purpose': 'v19_same_source_live_llm_toolkit_off_on_with_fixed_references',
            'arms': list(audit.ARMS), 'cases': ['synthetic_case'], 'archive_sha256': 'a' * 64})
        for arm in audit.ARMS:
            run = root / 'arms' / arm / 'runs/adaptive/synthetic_case'; work = run / 'task/frankenml_runs/run0'
            put(work / 'trials.json', [])
            put(work / 'research_results.json', [])
            events = [{'event': 'response', 'call': 1, 'purpose': 'planner', 'status': 'ok',
                'response': json.dumps({'candidates': [{'hypothesis': 'PRIVATE_RAW_REASON', 'feature_code': 'PRIVATE_CODE',
                    'evidence_claims': [{'fact_id': 'oc_sk_PRIVATE_SECRET', 'value': 1}]}]})},
                {'event': 'proposal_rejected', 'reason': 'unknown_feature_column',
                    'error': 'PRIVATE_ERROR containing oc_sk_PRIVATE_SECRET and parent override'}]
            (work / 'llm_events.jsonl').write_text(''.join(json.dumps(e) + '\n' for e in events))
            if complete:
                put(root / 'receipts' / arm / 'synthetic_case/harness_receipt.json',
                    {'completed': True, 'case': 'synthetic_case', 'arm': arm, 'passed': False,
                     'plan_sha256': hashlib.sha256((root / 'comparison_plan.json').read_bytes()).hexdigest(),
                     'outer_labels_opened': False})

    def test_incomplete_requires_flag_and_complete_failure_is_not_promoted_to_success(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); self.fixture(root)
            with self.assertRaisesRegex(ValueError, 'allow-incomplete'):
                audit.audit_run(root, 'synthetic_case', 'toolkit_on')
            row = audit.audit_run(root, 'synthetic_case', 'toolkit_on', True)
            self.assertFalse(row['completed']); self.assertTrue(row['snapshot'])
            self.fixture(root, complete=True)
            row = audit.audit_run(root, 'synthetic_case', 'toolkit_on')
            self.assertEqual(row['status'], 'completed_failed')

    def test_cli_exclusive_output_and_no_raw_response_error_code_or_secret(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / 'suite'; self.fixture(root)
            output = Path(tmp) / 'audit'
            args = ['--root', str(root), '--case', 'synthetic_case', '--allow-incomplete', '--output-dir', str(output)]
            with redirect_stdout(io.StringIO()): self.assertEqual(audit.main(args), 0)
            text = (output / 'toolkit_behavior.json').read_text()
            for forbidden in ('PRIVATE_RAW_REASON', 'PRIVATE_CODE', 'PRIVATE_ERROR', 'oc_sk_PRIVATE_SECRET'):
                self.assertNotIn(forbidden, text)
            result = json.loads(text)
            self.assertEqual(result['schema_version'], 3)
            self.assertFalse(result['all_requested_runs_completed'])
            self.assertFalse(result['predictions_read']); self.assertFalse(result['outer_labels_read'])
            with self.assertRaises(FileExistsError): audit.main(args)


if __name__ == '__main__': unittest.main()
