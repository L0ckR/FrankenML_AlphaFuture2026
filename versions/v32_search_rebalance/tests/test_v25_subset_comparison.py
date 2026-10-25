"""Synthetic protocol and provenance checks; no models, HTTP or real labels."""
import copy
import contextlib
import importlib.util
import io
import json
import os
import struct
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
import zipfile
from unittest.mock import Mock, patch

import numpy as np

SPEC = importlib.util.spec_from_file_location('v25_runner', Path(__file__).resolve().parents[1] / 'scripts/run_v25_subset_comparison.py')
m = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(m)


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


def synthetic_manifest(root):
    files = ('task.md', 'metadata.json', 'data/train.csv', 'data/test.csv',
             'data/sample_submission.csv', 'data/dataset_config.json')
    cases = {}
    for name in m.CASES:
        folder = root / name
        classification = name in (m.ORIGINALS[1], m.FRESH[1])
        meta = {'name': name, 'task_type': 'classification' if classification else 'regression',
                'metric': 'macro_f1' if classification else 'rmse', 'target': 'y', 'id_columns': ['id']}
        for relative in files:
            p = folder / relative
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text('{}')
        write(folder / 'metadata.json', {**meta, 'output_kind': 'values'})
        inputs = {relative: m.sha(folder / relative) for relative in files}
        split = {'train_indices': [0, 2], 'valid_indices': [1], 'confirmation_indices': [],
                 'excluded_indices': [], 'seed': 20261028, 'source_train_sha256': inputs['data/train.csv']}
        split_path = root / (name + '_split.json')
        write(split_path, split)
        bundle = root / (name + '_bundle.pkl'); bundle.write_bytes(b'synthetic-not-unpickled')
        contract = {'source_archive_sha256': m.BASELINE_SHA, 'source_input_sha256': inputs,
            'split_sha256': m.sha(split_path), 'models_fitted': 0, 'provider_calls': 0, 'outer_labels_read': False,
            'canonical_metadata': {**meta, 'output_kind': 'labels' if classification else 'regression'},
            'preparer_sha256': m.sha(m.ROOT / 'scripts/prepare_v25_constructor.py'),
            'matrix_bundle': {'path': str(bundle), 'sha256': m.sha(bundle)}}
        contract_path = root / (name + '_contract.json'); write(contract_path, contract)
        labels = root / (name + '_labels.npz'); labels.write_bytes(b'not-an-array-never-opened')
        cases[name] = {'case_directory': str(folder), 'metadata': {**contract['canonical_metadata'],
            'audit_labels_previously_revealed': name in m.ORIGINALS}, 'input_sha256': inputs,
            'evaluator_path': str(labels), 'evaluator_sha256': m.sha(labels),
            'common_split': {'path': str(split_path), 'sha256': m.sha(split_path),
                'source_archive_sha256': m.BASELINE_SHA,
                'engine_split_hash': m.hashlib.sha256(struct.pack('<3q', 0, 2, 1)).hexdigest()},
            'input_contract': {'path': str(contract_path), 'sha256': m.sha(contract_path)}}
    path = root / 'manifest.json'; write(path, {'cases': cases})
    return path, SimpleNamespace(automl=SimpleNamespace(INPUT_FILES=files),
                                scoring=SimpleNamespace(validate_metadata=lambda value: None))


def synthetic_screen(work):
    common = {'train_indices': [0, 1, 2, 3], 'valid_indices': [5, 4], 'confirmation_indices': [6]}
    parent = {'trial_id': 't000', 'effective_config': {'family': 'ridge', 'alpha': 1},
              'purpose': 'primary_search', 'status': 'ok'}
    child = {'trial_id': 't001', 'effective_config': {'family': 'ridge', 'alpha': 2},
             'purpose': 'primary_search', 'status': 'ok', 'training_completed': True,
             'actual_training_rows': 4, 'split_hash': 'primaryhash'}
    plan = {'available': True, 'plan_sha256': 'planhash'}
    write(work / 'screening_plan.json', plan)
    fits, identities = [], []
    for side, recipe, score in [('baseline', parent, 1.), ('candidate', child, .9)]:
        identity = 'screen_0000_screen_0_' + side
        folder = work / 'screen_fits' / identity
        folder.mkdir(parents=True)
        np.savez_compressed(folder / 'screen_split.npz', train_idx=np.array([0, 2]), valid_idx=np.array([5, 4]))
        lowsha = m.hashlib.sha256(np.array([0, 2], dtype='<i8').tobytes()).hexdigest()
        validsha = m.hashlib.sha256(np.array([5, 4], dtype='<i8').tobytes()).hexdigest()
        fidelity = {'plan_sha256': 'planhash', 'rung_id': 'screen_0', 'train_indices_sha256': lowsha,
                    'valid_indices_sha256': validsha, 'actual_fraction': .5, 'train_rows': 2,
                    'full_fidelity': False, 'split_file_sha256': m.sha(folder / 'screen_split.npz')}
        fit = {'trial_id': identity, 'path': str(folder), 'purpose': 'hypothesis_screening',
            'publication_authorized': False, 'status': 'ok', 'score': score, 'worker_started': True,
            'training_completed': True, 'actual_training_rows': 2, 'actual_training_target_rows': 2,
            'actual_validation_rows': 2, 'actual_test_rows': 2, 'fidelity': fidelity,
            'split_hash': m.canonical_sha({'plan': 'planhash', 'train': lowsha, 'valid': validsha}),
            'effective_config': recipe['effective_config'],
            'execution_settings': {'seed': 20261028, 'time_cap_seconds': 15}}
        write(folder / 'evidence.json', fit)
        fits.append(fit)
        identities.append({'recipe_sha256': m.canonical_sha(fit['effective_config']),
            'train_indices_sha256': lowsha, 'valid_indices_sha256': validsha,
            'seed': 20261028, 'time_cap_seconds': 15, 'metric': 'rmse'})
    evidence = {'available': True, 'publication_authorized': False, 'full_promotion_required': True,
                'baseline_score': 1., 'candidate_score': .9, 'utility_gain': .1, 'uncertain': True}
    observation = {'plan_sha256': 'planhash', 'rung_id': 'screen_0', 'train_rows': 2, 'full_fidelity': False,
        'baseline_identity': identities[0], 'candidate_identity': identities[1],
        'baseline_fit_id': fits[0]['trial_id'], 'candidate_fit_id': fits[1]['trial_id'],
        'baseline_cached': False, 'evidence': evidence}
    result = {'trial_id': 'screen_0000', 'tool': 'screen_hypothesis', 'status': 'ok',
        'candidate_sha256': m.canonical_sha(child['effective_config']), 'candidate_family': 'ridge',
        'baseline_trial_id': 't000', 'publication_authorized': False, 'full_promotion_required': True,
        'full_data_quality_measured': False, 'secondary_confirmed': False, 'action': 'promote_full',
        'reason': 'uncertain', 'physical_fit_attempts': 2, 'observations': [observation], 'elapsed_seconds': 10,
        'full_trial_id': 't001', 'full_training_status': 'ok', 'full_training_completed': True, 'full_training_rows': 4}
    compact = {'candidate_sha256': result['candidate_sha256'], 'candidate_family': 'ridge',
        'baseline_trial_id': 't000', 'decision': 'promote_full', 'reason': 'uncertain',
        'physical_fit_attempts': 2, 'elapsed_seconds': 10, 'full_promotion_required': True,
        'publication_authorized': False, 'rungs': [{'train_rows': 2, **evidence}]}
    research = [{'trial_id': 'screen_0000', 'tool': 'screen_hypothesis', 'status': 'ok',
                 'new_training_performed': True, 'screening': compact}]
    report = {'split_hash': 'primaryhash', 'selection': {'members': [{'trial_id': 't001', 'weight': 1}]},
        'screening': {'enabled': True, 'plan': plan, 'physical_fit_attempts': 2, 'successful_fits': 2,
            'hypotheses_considered': 1, 'screened_out': 0, 'subset_predictions_enter_ensemble': False}}
    events = [{'event': 'request', 'call': 3, 'evidence_summary': {
        'research_result_evidence': copy.deepcopy(research), 'observed_facts': [
            {'fact_id': 'screen_0000:screening.rung.0.candidate_score', 'value': .9},
            {'fact_id': 'screen_0000:screening.publication_authorized', 'value': False}]}}]
    write(work / 'screen_trials.json', fits)
    write(work / 'screening_results.json', [result])
    return {'work': work, 'report': report, 'primary': [parent, child], 'events': events,
            'research': research, 'common': common, 'metric': 'rmse', 'expected': True}, fits, result


class ProtocolTests(unittest.TestCase):
    def provider_file(self, root, endpoint='https://example.invalid/correct/'):
        path = root / 'credentials.json'
        write(path, {'OPENAI_API_KEY': 'private-synthetic-token-never-save', 'OPENAI_MODEL': m.MODEL,
                     'OPENAI_BASE_URL': endpoint, 'FRANKEN_LLM_PROVIDER_HEADERS': 'opencode_go'})
        return path

    def test_exact_envmap_removes_conflicting_ambient_provider_aliases(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = self.provider_file(Path(tmp))
            with patch.dict(os.environ, {'OPENAI_BASE_URL': 'https://wrong.invalid',
                    'OPENAI_MODEL': 'wrong-model', 'FRANKEN_LLM_BASE_URL': 'https://another.invalid',
                    'FRANKEN_LLM_MODEL': 'another-model', 'FRANKEN_LLM_API_KEY': 'ambient-secret'}):
                env = m.credential_environment(path)
            identity = m.public_provider_identity(env)
            self.assertEqual(identity['base_url_sha256'], m.hashlib.sha256(b'https://example.invalid/correct').hexdigest())
            self.assertEqual(identity['model'], m.MODEL)
            self.assertNotIn('FRANKEN_LLM_BASE_URL', env)
            self.assertNotIn('FRANKEN_LLM_MODEL', env)
            self.assertNotIn('FRANKEN_LLM_API_KEY', env)

    def test_freeze_uses_envmap_and_never_persists_credential(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            credentials = self.provider_file(root)
            archive = root / 'archive.zip'; archive.write_bytes(b'synthetic-archive')
            baseline = root / 'baseline.json'
            files = {'solution.py': b'synthetic-source'}
            write(baseline, {'archive': {'path': str(archive), 'sha256': m.sha(archive)},
                            'source_files': {k: m.hashlib.sha256(v).hexdigest() for k, v in files.items()}})
            manifest = root / 'data.json'; write(manifest, {})
            runtime = root / 'runtime.json'; write(runtime, {'base_venv': m.sys.prefix})
            base = SimpleNamespace(legacy=SimpleNamespace(utc=lambda: 'now', provider_identity=Mock(side_effect=AssertionError('ambient identity forbidden'))),
                                   verify_runtime=Mock(), write_new=write)
            args = SimpleNamespace(output=root / 'frozen', manifest=manifest, runtime_seal=runtime,
                                   credentials_env_file=credentials)
            captured = io.StringIO()
            with patch.object(m, 'helpers', return_value=(None, base)), patch.object(m, 'BASELINE_FREEZE', baseline), \
                 patch.object(m, 'BASELINE_SHA', m.sha(archive)), patch.object(m, 'archive_files', return_value=files), \
                 patch.object(m, 'manifest_cases', return_value={}), patch.object(m, 'dependencies', return_value={}), \
                 patch.object(m, 'resource_preflight', return_value={}), \
                 patch.dict(os.environ, {'OPENAI_BASE_URL': 'https://wrong.invalid', 'OPENAI_MODEL': 'wrong'}), \
                 contextlib.redirect_stdout(captured):
                m.freeze(args)
            saved = (args.output / 'comparison_plan.json').read_text()
            plan = json.loads(saved)
            self.assertEqual(plan['provider'], m.public_provider_identity(m.credential_environment(credentials)))
            self.assertEqual(plan['provider_identity_source'], 'validated_credentials_envmap_public_fields_only')
            self.assertNotIn('private-synthetic-token-never-save', saved + captured.getvalue())
            self.assertNotIn('OPENAI_API_KEY', saved)

    def test_launch_endpoint_mismatch_fails_before_process_log_lock_or_attempt(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            credentials = self.provider_file(root)
            env = m.credential_environment(credentials)
            plan = {'provider': {**m.public_provider_identity(env), 'base_url_sha256': 'old-wrong-route'}}
            args = SimpleNamespace(protocol=root / 'plan.json', credentials_env_file=credentials, phase='all', resume=False)
            with patch.object(m, 'verify', return_value=(plan, SimpleNamespace())), patch.object(m.subprocess, 'Popen') as spawn:
                with self.assertRaisesRegex(ValueError, 'no process or attempt'):
                    m.launch(args)
                spawn.assert_not_called()
            self.assertEqual(sorted(p.name for p in root.iterdir()), ['credentials.json'])

    def test_launch_passes_same_validated_env_without_serializing_key(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            credentials = self.provider_file(root)
            plan_path = root / 'plan.json'
            plan = {'provider': m.public_provider_identity(m.credential_environment(credentials))}
            write(plan_path, plan)
            args = SimpleNamespace(protocol=plan_path, credentials_env_file=credentials, phase='all', resume=False)
            base = SimpleNamespace(write_new=write, legacy=SimpleNamespace(utc=lambda: 'now'))
            captured = io.StringIO()
            with patch.object(m, 'verify', return_value=(plan, base)), \
                 patch.object(m.subprocess, 'Popen', return_value=SimpleNamespace(pid=123)) as spawn, \
                 patch.object(m, 'process_identity', return_value={'pid': 123, 'start_ticks': '1'}), \
                 contextlib.redirect_stdout(captured):
                m.launch(args)
            child_env = spawn.call_args.kwargs['env']
            self.assertEqual(m.public_provider_identity(child_env), plan['provider'])
            self.assertEqual(child_env['OPENAI_API_KEY'], 'private-synthetic-token-never-save')
            outputs = captured.getvalue() + (root / 'detached_launch_000.json').read_text() + (root / 'detached_000.log').read_text()
            self.assertNotIn('private-synthetic-token-never-save', outputs)
            self.assertNotIn('OPENAI_API_KEY', outputs)

    def test_canonical_metadata_is_independent_of_public_loader_inference(self):
        with tempfile.TemporaryDirectory() as tmp:
            path, base = synthetic_manifest(Path(tmp))
            self.assertEqual(set(m.manifest_cases(path, base)), set(m.CASES))
            entry = m.read(path)['cases'][m.CASES[0]]
            (Path(entry['case_directory']) / 'metadata.json').write_text('{"changed":true}')
            with self.assertRaises(ValueError):
                m.manifest_cases(path, base)

    def test_resealed_contract_cannot_change_canonical_task_identity(self):
        with tempfile.TemporaryDirectory() as tmp:
            path, base = synthetic_manifest(Path(tmp))
            manifest = m.read(path)
            entry = manifest['cases'][m.CASES[0]]
            contract = m.read(entry['input_contract']['path'])
            contract['canonical_metadata']['target'] = 'different'
            write(Path(entry['input_contract']['path']), contract)
            entry['input_contract']['sha256'] = m.sha(entry['input_contract']['path'])
            write(path, manifest)
            with self.assertRaisesRegex(ValueError, 'Canonical metadata'):
                m.manifest_cases(path, base)

    def test_two_live_arms_eight_fixed_jobs_same_per_case_resources(self):
        jobs = m.schedule()
        self.assertEqual(len(jobs), 8)
        self.assertEqual(set(j['arm'] for j in jobs), {'baseline_v24', 'subset_v25'})
        self.assertEqual(m.SETTINGS['seconds'], 3600)
        self.assertEqual(m.SETTINGS['memory_mb'], 24576)
        for case in m.CASES:
            self.assertEqual(len({tuple(j['cpus']) for j in jobs if j['case'] == case}), 1)
        for batch in range(4):
            left, right = [j for j in jobs if j['batch'] == batch]
            self.assertFalse(set(left['cpus']) & set(right['cpus']))
            self.assertNotEqual(left['arm'], right['arm'])
        self.assertEqual([j['arm'] for j in jobs[:4]],
                         ['baseline_v24', 'subset_v25', 'subset_v25', 'baseline_v24'])

    def test_inherited_explicit_caps_and_other_credentials_cannot_leak(self):
        inherited = {key: '0' for key in m.UNSET_CAPS}
        inherited.update(OPENAI_API_KEY='synthetic', OPENAI_MODEL=m.MODEL,
                         OPENAI_BASE_URL='https://example.invalid', FRANKEN_SCREENING='0', OTHER_API_KEY='other',
                         FRANKEN_LLM_CONTEXT_CHARS='9000', FRANKEN_LLM_CONTEXT_TOKENS='4096',
                         FRANKEN_LLM_REPLY_RESERVE_TOKENS='1024')
        with patch.dict(os.environ, inherited):
            environments = {arm: m.environment({'provider': {'provider_headers': 'opencode_go'},
                'arm_context': m.ARM_CONTEXT}, Path('/synthetic'), arm) for arm in m.ARMS}
        for arm, env in environments.items():
            self.assertFalse(set(m.UNSET_CAPS) & env.keys())
            self.assertNotIn('FRANKEN_SCREENING', env)
            self.assertNotIn('OTHER_API_KEY', env)
            self.assertEqual(env['FRANKEN_BUDGET_MODE'], 'time')
            self.assertEqual(env['FRANKEN_LLM'], '1')
            self.assertEqual(env['FRANKEN_LLM_EXECUTION'], 'async')
            self.assertTrue(all(env[k] == v for k, v in m.ARM_CONTEXT[arm]['environment'].items()))
            self.assertFalse(set(m.ARM_CONTEXT[arm]['unset_environment']) & env.keys())
        changed = {k for k in set(environments[m.ARMS[0]]) | set(environments[m.ARMS[1]])
                   if environments[m.ARMS[0]].get(k) != environments[m.ARMS[1]].get(k)}
        self.assertEqual(changed, {'FRANKEN_LLM_CONTEXT_CHARS', 'FRANKEN_LLM_CONTEXT_TOKENS',
                                  'FRANKEN_LLM_REPLY_RESERVE_TOKENS'})
        self.assertEqual(m.SETTINGS['llm_max_tokens'], 16000000)
        self.assertNotIn('llm_context_chars', m.SETTINGS)

    def test_undeclared_arm_context_cannot_be_used_to_run(self):
        with self.assertRaisesRegex(ValueError, 'context policy'):
            m.environment({'arm_context': {}}, Path('/synthetic'), m.ARMS[1])

    def test_archive_inventory_accepts_optional_python_only_format(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'python_only.zip'
            with zipfile.ZipFile(path, 'w') as archive:
                archive.writestr('solution.py', 'pass\n')
                archive.writestr('frankenml_embedded_vocab.py', 'VOCAB = {}\n')
            self.assertEqual(set(m.archive_files(path)), {'solution.py', 'frankenml_embedded_vocab.py'})

    def test_python_only_does_not_authorize_arbitrary_text_or_wrong_requirements(self):
        with tempfile.TemporaryDirectory() as tmp:
            for extra, data in [('notes.txt', b'not allowed'), ('requirements.txt', b'untrusted-dependency')]:
                path = Path(tmp) / (extra + '.zip')
                with zipfile.ZipFile(path, 'w') as archive:
                    archive.writestr('solution.py', 'pass\n')
                    archive.writestr(extra, data)
                with self.assertRaises(ValueError):
                    m.archive_files(path)

    def test_legacy_official_requirements_remain_accepted_unchanged(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'legacy.zip'
            with zipfile.ZipFile(path, 'w') as archive:
                archive.writestr('solution.py', 'pass\n')
                archive.writestr('requirements.txt', (m.ROOT / 'official/requirements.txt').read_bytes())
            self.assertIn('requirements.txt', m.archive_files(path))
            _, base = m.helpers()
            self.assertIsNot(base.legacy.release_files, m.archive_files)
            self.assertEqual(base.legacy.release_files(path), m.archive_files(path))

    def test_all_eight_barrier_precedes_any_outer_load(self):
        with patch.object(m, 'verify', return_value=({}, SimpleNamespace())), \
             patch.object(m, 'completed', side_effect=ValueError('missing eighth receipt')), patch('numpy.load') as load:
            with self.assertRaisesRegex(ValueError, 'eighth'):
                m.evaluate(SimpleNamespace(protocol=Path('/never/plan.json')))
            load.assert_not_called()

    def test_exclusive_evaluation_marker_precedes_outer_load(self):
        base = SimpleNamespace(write_new=Mock(side_effect=FileExistsError('already evaluated')),
                               legacy=SimpleNamespace(utc=lambda: 'now'))
        with patch.object(m, 'verify', return_value=({'candidate_binding': 'binding'}, base)), \
             patch.object(m, 'completed', return_value={}), patch.object(m, 'sha', return_value='hash'), \
             patch('numpy.load') as load:
            with self.assertRaises(FileExistsError):
                m.evaluate(SimpleNamespace(protocol=Path('/never/plan.json')))
            load.assert_not_called()

    def test_rmse_direction_and_actual_llm_treatment_separate(self):
        current = {'passed': True, 'outer_metrics': {'rmse': 1.}, 'activity': {'trained_llm_treatment_received': True}}
        baseline = {'passed': True, 'outer_metrics': {'rmse': 2.}, 'activity': {'trained_llm_treatment_received': False}}
        self.assertEqual(m.compare(current, baseline, 'rmse')['quality_gain'], 1.)
        self.assertFalse(m.compare(current, baseline, 'rmse', True)['available'])
        baseline['passed'] = False
        self.assertFalse(m.compare(current, baseline, 'rmse')['available'])

    def test_credential_loader_disallows_model_fallback_and_extra_fields(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / 'private.json'
            write(p, {'OPENAI_API_KEY': 'synthetic', 'OPENAI_MODEL': 'another-model'})
            with self.assertRaises(ValueError):
                m.credential_environment(p)
            write(p, {'OPENAI_API_KEY': 'synthetic', 'OPENAI_MODEL': m.MODEL, 'OPENAI_ORG_ID': 'extra'})
            with self.assertRaises(ValueError):
                m.credential_environment(p)

    def test_host_core_and_ram_guards(self):
        host = {'affinity_cpus': list(range(16)), 'topology': [
            {'cpu': c, 'package': 0, 'core': c // 2} for c in range(16)],
            'total_mib': 61000, 'available_mib': 58000, 'memory_max': 'max', 'cpu_max': 'max 100000'}
        with patch.object(m, 'host_resources', return_value=host):
            m.resource_preflight()
            host['topology'][8]['core'] = 0
            with self.assertRaises(ValueError): m.resource_preflight()
            host['topology'][8]['core'] = 4
            host['available_mib'] = 49000
            with self.assertRaises(ValueError): m.resource_preflight()


class ContextAuditTests(unittest.TestCase):
    def setUp(self):
        self.arm = 'subset_v25'
        self.env = dict(m.ARM_CONTEXT[self.arm]['environment'])
        self.summary = {'window_tokens': 65536, 'reply_reserve_tokens': 8192,
            'template_overhead_reserved_tokens': 1024, 'explicit_payload_char_cap': None,
            'tokenizer_reference': 'Qwen/Qwen3.8-27B', 'runtime_downloads': False,
            'server_output_limit_set': False}
        self.measurement = {'fits': True, 'window_tokens': 65536, 'system_tokens': 1000,
            'content_tokens': 55320, 'input_tokens': 57344, 'total_budgeted_tokens': 65536,
            'template_overhead_reserved_tokens': 1024, 'reserved_response_tokens': 8192,
            'packing_slack_tokens': 0, 'explicit_payload_char_cap': None,
            'server_template_exact': False, 'server_output_limit_set': False,
            'token_count_method': 'qwen3.8_reference_bpe', 'text_token_count_exact_for_reference': True}
        self.usage = {'context_budget': self.summary}
        self.events = [{'event': 'configuration', 'context_budget': self.summary},
            {'event': 'request', 'call': 1, 'context_budget': self.measurement, 'input_characters': 200000}]

    def audit(self):
        return m.context_audit(self.arm, self.env, self.usage, self.events)

    def test_full_messages_plus_reply_fit_at_exact64k_boundary(self):
        result = self.audit()
        self.assertTrue(result['passed'], result['errors'])
        self.assertEqual(result['max_observed_reference_total_with_reply_tokens'], 65536)
        self.assertEqual(result['max_observed_input_characters'], 200000)
        self.assertFalse(result['provider_native_token_count_verified'])
        self.assertEqual(result['provider_model'], 'mimo-v2.6-flash')

    def test_one_token_over_boundary_is_rejected_even_when_claimed_to_fit(self):
        for key in ('content_tokens', 'input_tokens', 'total_budgeted_tokens'):
            self.measurement[key] += 1
        self.assertFalse(self.audit()['passed'])

    def test_reply_reservation_cannot_be_omitted_or_become_server_generation_cap(self):
        self.measurement['reserved_response_tokens'] = 0
        self.measurement['total_budgeted_tokens'] -= 8192
        self.assertFalse(self.audit()['passed'])
        self.measurement['reserved_response_tokens'] = 8192
        self.measurement['total_budgeted_tokens'] += 8192
        self.measurement['server_output_limit_set'] = True
        self.assertFalse(self.audit()['passed'])

    def test_legacy_character_override_cannot_silently_limit_new_arm(self):
        self.env['FRANKEN_LLM_CONTEXT_CHARS'] = '18000'
        self.assertFalse(self.audit()['passed'])
        self.env.pop('FRANKEN_LLM_CONTEXT_CHARS')
        self.summary['explicit_payload_char_cap'] = 18000
        self.assertFalse(self.audit()['passed'])

    def test_native_tokenizer_or_template_claim_is_rejected(self):
        self.measurement['token_count_method'] = 'mimo_native'
        self.assertFalse(self.audit()['passed'])
        self.measurement['token_count_method'] = 'qwen3.8_reference_bpe'
        self.measurement['server_template_exact'] = True
        self.assertFalse(self.audit()['passed'])

    def test_explicit_upper_bound_fallback_is_reported_without_exactness_claim(self):
        self.measurement['token_count_method'] = 'qwen3.8_reference_with_utf8_upper_bound'
        self.measurement['text_token_count_exact_for_reference'] = False
        result = self.audit()
        self.assertTrue(result['passed'], result['errors'])
        self.assertEqual(result['reference_token_count_methods'], {'qwen3.8_reference_with_utf8_upper_bound': 1})

    def test_no_requests_does_not_fabricate_observed_token_measurement(self):
        self.events.pop()
        result = self.audit()
        self.assertTrue(result['passed'], result['errors'])
        self.assertEqual(result['request_count'], 0)
        self.assertIsNone(result['max_observed_reference_total_with_reply_tokens'])

    def test_baseline_remains_exact_legacy_policy_with_no_reference_count_claim(self):
        result = m.context_audit('baseline_v24', {'FRANKEN_LLM_CONTEXT_CHARS': '18000'}, {},
            [{'event': 'request', 'call': 1, 'input_characters': 17500}])
        self.assertTrue(result['passed'], result['errors'])
        self.assertIsNone(result['max_observed_reference_input_tokens'])
        result = m.context_audit('baseline_v24', {'FRANKEN_LLM_CONTEXT_CHARS': '18000',
            'FRANKEN_LLM_CONTEXT_TOKENS': '65536'}, {}, [])
        self.assertFalse(result['passed'])


class ScreeningAuditTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.args, self.fits, self.result = synthetic_screen(Path(self.temp.name))

    def save(self):
        work = self.args['work']
        write(work / 'screen_trials.json', self.fits)
        write(work / 'screening_results.json', [self.result])
        for fit in self.fits:
            write(Path(fit['path']) / 'evidence.json', fit)

    def test_full_provenance_passes_without_loading_any_predictions(self):
        result = m.screening_audit(**self.args)
        self.assertTrue(result['passed'], result['errors'])
        self.assertEqual(result['promoted_full_trial_ids'], ['t001'])
        self.assertEqual(len(result['verified_visible_facts']), 2)

    def test_confirmed_row_leak_is_rejected_even_when_file_hash_updated(self):
        fit = self.fits[1]
        p = Path(fit['path']) / 'screen_split.npz'
        np.savez_compressed(p, train_idx=np.array([0, 6]), valid_idx=np.array([5, 4]))
        fit['fidelity']['split_file_sha256'] = m.sha(p)
        self.save()
        result = m.screening_audit(**self.args)
        self.assertFalse(result['passed'])
        self.assertIn('strict_training_subset_same_validation_no_confirmation', [e['reason'] for e in result['errors']])

    def test_changed_validation_order_fails(self):
        fit = self.fits[1]
        p = Path(fit['path']) / 'screen_split.npz'
        np.savez_compressed(p, train_idx=np.array([0, 2]), valid_idx=np.array([4, 5]))
        fit['fidelity']['split_file_sha256'] = m.sha(p)
        self.save()
        self.assertFalse(m.screening_audit(**self.args)['passed'])

    def test_worker_training_rows_must_match_subset(self):
        self.fits[1]['actual_training_rows'] = 4
        self.save()
        self.assertFalse(m.screening_audit(**self.args)['passed'])

    def test_low_fidelity_model_cannot_enter_selected_ensemble(self):
        self.args['report']['selection']['members'][0]['trial_id'] = self.fits[1]['trial_id']
        self.assertFalse(m.screening_audit(**self.args)['passed'])

    def test_promotion_requires_exact_recipe_and_all_primary_rows(self):
        self.args['primary'][1]['effective_config']['alpha'] = 9
        self.assertFalse(m.screening_audit(**self.args)['passed'])
        self.args['primary'][1]['effective_config']['alpha'] = 2
        self.args['primary'][1]['actual_training_rows'] = 2
        self.result['full_training_rows'] = 2
        self.save()
        self.assertFalse(m.screening_audit(**self.args)['passed'])

    def test_reported_inner_gain_is_replayed_from_saved_worker_scores(self):
        self.result['observations'][0]['evidence']['utility_gain'] = 1.
        self.save()
        self.assertFalse(m.screening_audit(**self.args)['passed'])

    def test_feedback_cannot_rewrite_saved_scalar_or_boolean_type(self):
        self.args['events'][0]['evidence_summary']['observed_facts'][1]['value'] = 0
        self.assertFalse(m.screening_audit(**self.args)['passed'])

    def test_legacy_research_exemption_is_only_for_independently_verified_screening(self):
        screening = m.screening_audit(**self.args)
        legacy = {'errors': [{'reason': 'invalid_research_action_identity', 'trial_id': 'screen_0000'},
                            {'reason': 'secondary_fit_provenance_mismatch', 'trial_id': 'research_0000'}]}
        adjusted = m.integrate_screening_research_audit(legacy, screening)
        self.assertFalse(adjusted['passed'])
        self.assertEqual(len(adjusted['errors']), 1)
        self.assertEqual(adjusted['errors'][0]['trial_id'], 'research_0000')
        screening['passed'] = False
        self.assertEqual(len(m.integrate_screening_research_audit(legacy, screening)['errors']), 2)

    def test_unfulfilled_promotion_is_reported_without_fabricating_full_training(self):
        for key in ('full_trial_id', 'full_training_status', 'full_training_completed', 'full_training_rows'):
            self.result.pop(key)
        self.save()
        result = m.screening_audit(**self.args)
        self.assertTrue(result['passed'], result['errors'])
        self.assertEqual(result['unfulfilled_promotion_ids'], ['screen_0000'])
        self.assertEqual(result['promoted_full_trial_ids'], [])

    def test_baseline_rejects_any_screening_artifacts(self):
        self.args['expected'] = False
        self.assertFalse(m.screening_audit(**self.args)['passed'])


if __name__ == '__main__':
    unittest.main()
