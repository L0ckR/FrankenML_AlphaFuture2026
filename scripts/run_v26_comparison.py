#!/usr/bin/env python3
"""Four exact live-LLM releases, fixed hour ceilings, sixteen-attempt outer barrier."""
from __future__ import annotations
import argparse, copy, hashlib, importlib.util, json, math, os
from pathlib import Path
import shutil, stat, struct, subprocess, sys, time, urllib.parse, zipfile
ROOT = Path(__file__).resolve().parents[1]
EXPERIMENT = ROOT/'experiments/v26_20261023'
QUICK = ROOT/'scripts/run_v22_llm_selection.py'
QUICK_SHA = 'b1bd75ee5e5d352e2dbefcb79b4154e07b5b63f49cfe2a8a289731a1f34cf2f0'
ORIGINALS = ('original_regression','original_classification_shift')
FRESH = ('sgemm_runtime','twenty_newsgroups_text')
CASES = ORIGINALS+FRESH
ARMS = ('v19_runtimefix','v22','v25_control','v26')
CONTROL = 'v25_control'
RECOMMENDATION_PRIORITY = ('v26','v25_control','v22','v19_runtimefix')
SELECTION_RULE = 'equal-weight mean (control_error-arm_error)/max(control_error,1e-12); RMSE error=RMSE, macroF1 error=1-F1; all4 technical+treatment+feedback gates; strictlypositive gain >1e-12; numerical ties within1e-12 retained as co-winners; recommendation priority v26,v25_control,v22,v19_runtimefix for positive ties, eligible control if no positive winner; never per-case routing'
MODEL = 'mimo-v2.6-flash'
PURPOSE = 'four_live_llm_releases_fixed_hour_global_selection'
SETTINGS = {'seconds':3600,'threads':8,'memory_mb':24576,'seed':20261028,
    'policy':'portfolio','refit':True,'trial_seconds':720,
    'trials':10000,'secondary_fits':40000,'llm_max_calls':1000,'llm_max_tokens':16000000}
CPU_POOLS = (tuple(range(8)),tuple(range(8,16)))
ARCHIVE_PINS = {
    'v19_runtimefix':('submissions/frankenml_solution_v19_rev1_runtimefix_flat.zip','d446359d2e8e9bdce62b738cf38919b12c9538703df7e8a3f6f92ebdfecdb5f2'),
    'v22':('submissions/frankenml_solution_v22_flat.zip','ea042b34314b010f1a8d7f8241155468fb9ecf8fee90a885c578c7e4500b235a'),
    'v25_control':('submissions/frankenml_solution_v25_rev2_context64k_flat.zip','014cc23f80b512a08aac0c7abea0a5bb707664768ef9624601307cd71b5c4b16')}
ARM_MODE = {arm:{'execution':'sync' if arm in ARMS[:2] else 'async',
    'budget_mode':'count' if arm in ARMS[:2] else 'time'} for arm in ARMS}
REQUESTED_CAPS = {'FRANKEN_MAX_TRIALS':'10000','FRANKEN_MAX_SECONDARY_FITS':'40000',
                  'FRANKEN_LLM_MAX_CALLS':'1000','FRANKEN_LLM_MAX_TOKENS':'16000000'}
ARM_CONTEXT = {}
ARM_CONTEXT = {'v19_runtimefix': {'kind': 'legacy_payload_character_cap', 'environment': {'FRANKEN_LLM_CONTEXT_CHARS': '18000'}, 'unset_environment': ['FRANKEN_LLM_CONTEXT_TOKENS', 'FRANKEN_LLM_REPLY_RESERVE_TOKENS'], 'payload_character_cap': 18000, 'window_tokens': None, 'reply_reserve_tokens': None, 'tokenizer_reference': None, 'provider_native_token_count_verified': False}, 'v22': {'kind': 'legacy_payload_character_cap', 'environment': {'FRANKEN_LLM_CONTEXT_CHARS': '18000'}, 'unset_environment': ['FRANKEN_LLM_CONTEXT_TOKENS', 'FRANKEN_LLM_REPLY_RESERVE_TOKENS'], 'payload_character_cap': 18000, 'window_tokens': None, 'reply_reserve_tokens': None, 'tokenizer_reference': None, 'provider_native_token_count_verified': False}, 'v25_control': {'kind': 'qwen_reference_token_admission', 'environment': {'FRANKEN_LLM_CONTEXT_TOKENS': '65536', 'FRANKEN_LLM_REPLY_RESERVE_TOKENS': '8192'}, 'unset_environment': ['FRANKEN_LLM_CONTEXT_CHARS'], 'payload_character_cap': None, 'window_tokens': 65536, 'reply_reserve_tokens': 8192, 'template_overhead_reserved_tokens': 1024, 'tokenizer_reference': 'Qwen/Qwen3.8-27B', 'provider_native_token_count_verified': False}, 'v26': {'kind': 'qwen_reference_token_admission', 'environment': {'FRANKEN_LLM_CONTEXT_TOKENS': '65536', 'FRANKEN_LLM_REPLY_RESERVE_TOKENS': '8192'}, 'unset_environment': ['FRANKEN_LLM_CONTEXT_CHARS'], 'payload_character_cap': None, 'window_tokens': 65536, 'reply_reserve_tokens': 8192, 'template_overhead_reserved_tokens': 1024, 'tokenizer_reference': 'Qwen/Qwen3.8-27B', 'provider_native_token_count_verified': False}}
LIMITATIONS = [
 'One seed and one split per task. Originals were previously exposed diagnostics; fresh SGEMM and 20Newsgroups targets remain sealed until all16 receipts, including failures.',
 'The same supplied outer rows and seed are used across releases. Inner development/confirmation policies remain version-specific and are separately frozen by exact-source constructor preflights.',
 'All arms request10000 primary,40000 secondary,1000 API and16M output emergency ceilings. Legacy hard clamps are recorded, never patched: V19/V22 primary200 and output1M, V22 secondary8, V19 no global secondary-fit setting. The hour is a ceiling, not a guaranteed duration.',
 'V19/V22 execute synchronous as shipped. V25 control explicitly uses async to match the previous comparison although its ZIP defaults sync. V26 is tested in its release-default async mode. This compares integrated releases, not a causal isolated component.',
 'V19/V22 context18000 characters; V25/V26 context65536 Qwen3.8-reference tokens including8192 reply reservation. This is not verified native MiMo token accounting. Output-spending caps are separate.',
 'Each attempt shares3600seconds across startup/imports/API/fits/refit/prediction. Both8CPU pools contain4physical cores with2SMT each.24GiB aggregate sampled RSS per run differs from32GiB release default; shared-host/provider latency remains a confound.',
 'Runtime seal covers source/native/distribution bytes, not all excluded mutable bytecode. No paid-model fallback, automatic attempt retry, posthoc dataset routing or outer-label tuning is permitted.',
 'Global version selection averages dimensionless per-task error gains against V25, not raw RMSE/F1. A version must pass all4 technical gates, receive valid LLM replies, train LLM proposals and deliver their measured evidence to a later valid LLM request on every task.',
 'Selected LLM lineage weight is descriptive and need not be positive. Mode wins do not identify causal benefit of generated code. No universal SOTA or platform-point claim follows.',
 'SGEMM uses a fixed predictor-hash40000-group sample on onehardware configuration.20Newsgroups uses the entire official by-date split with fixed header/footer/quote removal and training-only duplicate purging. Public corpora may have been in LLM pretraining.'
]
def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    value = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024**2), b''):
            value.update(block)
    return value.hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def helpers():
    require(sha(QUICK) == QUICK_SHA, 'Frozen executor adapter changed')
    spec = importlib.util.spec_from_file_location('_v25_quick_helpers', QUICK)
    quick = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(quick)
    base = quick.helpers()
    # Private imported module instances only; frozen scripts are never edited.
    base.MODEL = MODEL
    base.SEED = SETTINGS['seed']
    # Private module instance: the new sealed reader accepts a Python-only
    # candidate, and still requires exact official bytes for any supplied req.
    base.legacy.release_files = archive_files
    return quick, base


def archive_files(path):
    with zipfile.ZipFile(path) as archive:
        members = archive.infolist()
        names = [item.filename for item in members]
        require(len(names) == len(set(names)) and 'solution.py' in names,
                'Missing or duplicate release members')
        require(sum(item.file_size for item in members) <= 100000000, 'Release exceeds expanded size limit')
        for item in members:
            name = item.filename
            require(not item.is_dir() and '/' not in name and '\\' not in name
                    and not stat.S_ISLNK(item.external_attr >> 16)
                    and (name in {'solution.py', 'requirements.txt'}
                         or name.startswith('frankenml_') and name.endswith('.py')),
                    'Release must contain only flat source modules and official requirements')
        files = {name: archive.read(name) for name in names}
    require('requirements.txt' not in files or files['requirements.txt'] == (ROOT / 'official/requirements.txt').read_bytes(),
            'Release requirements differ from the official dependency list')
    return files


def topology():
    rows = []
    for cpu in sorted(os.sched_getaffinity(0)):
        folder = Path('/sys/devices/system/cpu') / f'cpu{cpu}' / 'topology'
        rows.append({'cpu': cpu, 'package': int((folder / 'physical_package_id').read_text()),
                     'core': int((folder / 'core_id').read_text()),
                     'siblings': (folder / 'thread_siblings_list').read_text().strip()})
    return rows


def host_resources():
    memory = dict(line.split(':', 1) for line in Path('/proc/meminfo').read_text().splitlines())
    return {'total_mib': int(memory['MemTotal'].split()[0]) / 1024,
            'available_mib': int(memory['MemAvailable'].split()[0]) / 1024,
            'affinity_cpus': sorted(os.sched_getaffinity(0)), 'topology': topology(),
            'cpu_max': Path('/sys/fs/cgroup/cpu.max').read_text().strip(),
            'memory_max': Path('/sys/fs/cgroup/memory.max').read_text().strip()}


def resource_preflight(jobs=2):
    host = host_resources()
    require(set(range(16)) <= set(host['affinity_cpus']), 'Both eight-CPU pools must be available')
    cores = []
    for pool in CPU_POOLS:
        selected = [(r['package'], r['core']) for r in host['topology'] if r['cpu'] in pool]
        unique = set(selected)
        require(len(unique) == 4 and all(selected.count(c) == 2 for c in unique),
                'Each CPU pool must contain four complete SMT core pairs')
        cores.append(unique)
    require(not cores[0] & cores[1], 'CPU pools share physical cores')
    require(2 * SETTINGS['memory_mb'] + 4096 <= host['total_mib'], 'Parallel memory ceilings oversubscribe host')
    require(jobs * SETTINGS['memory_mb'] + 2048 <= host['available_mib'], 'Insufficient currently available memory')
    if host['memory_max'] != 'max':
        require(int(host['memory_max']) / 1024**2 >= 2 * SETTINGS['memory_mb'] + 4096,
                'Cgroup memory limit cannot support the two predeclared jobs')
    if host['cpu_max'].split()[0] != 'max':
        quota, period = map(int, host['cpu_max'].split())
        require(quota / period >= 16, 'Cgroup CPU quota is below declared logical CPUs')
    return host


def canonical_sha(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
        separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def typed_same(left, right):
    if isinstance(left, bool) or isinstance(right, bool):
        return type(left) is type(right) and left == right
    return left == right


def delivered_subset(visible, saved):
    if isinstance(visible, dict):
        return isinstance(saved, dict) and all(k in saved and delivered_subset(v, saved[k]) for k, v in visible.items())
    if isinstance(visible, list):
        return isinstance(saved, list) and len(visible) <= len(saved) and all(
            delivered_subset(a, b) for a, b in zip(visible, saved))
    return typed_same(visible, saved)


def screening_audit(work, report, primary, events, research, common, metric, expected):
    """Replay identities and saved scalar evidence; never load labels/predictions.

    The only NPZ files opened here contain train/validation row indices. Inner
    bootstrap intervals are traced to persisted observations, not recalculated.
    """
    import numpy as np
    errors, verified, facts = [], [], []
    def check(ok, reason, **context):
        if not ok:
            errors.append({'reason': reason, **context})
        return ok
    def rows(path):
        return read(path) if path.is_file() else []
    fits = rows(work / 'screen_trials.json')
    results = rows(work / 'screening_results.json')
    summary = report.get('screening')
    if not expected:
        check(not fits and not results and not summary, 'baseline_has_no_subset_screening')
        return {'passed': not errors, 'errors': errors, 'verified_result_ids': [],
                'subset_fit_attempts': len(fits), 'available': False, 'expected': False}
    check(isinstance(summary, dict) and summary.get('enabled') is True, 'candidate_screening_enabled')
    summary = summary or {}
    primary_map = {r['trial_id']: r for r in primary}
    fit_map = {r['trial_id']: r for r in fits}
    result_map = {r['trial_id']: r for r in results}
    check(len(fit_map) == len(fits) and len(result_map) == len(results), 'unique_screening_identifiers')
    check(not set(fit_map) & set(primary_map), 'subset_fits_outside_primary_history')
    check(all(r.get('purpose', 'primary_search') == 'primary_search' for r in primary), 'primary_history_full_fidelity_only')
    selected = (report.get('selection') or {}).get('members', [])
    check(all(r.get('trial_id') in primary_map and r.get('trial_id') not in fit_map for r in selected),
          'only_full_primary_models_selected')
    plan_path = work / 'screening_plan.json'
    saved_plan = read(plan_path) if plan_path.exists() else None
    check(summary.get('plan') == saved_plan, 'screening_plan_summary_matches_saved')
    train, valid = common['train_indices'], common['valid_indices']
    train_set, confirmation = set(train), set(common['confirmation_indices'])
    valid_sha = hashlib.sha256(np.asarray(valid, dtype='<i8').tobytes()).hexdigest()
    disk_fits = {p.parent.name for p in (work / 'screen_fits').glob('*/evidence.json')}
    check(disk_fits == set(fit_map), 'all_subset_worker_records_represented')
    for identity, fit in fit_map.items():
        start = len(errors)
        folder = work / 'screen_fits' / identity
        fidelity = fit.get('fidelity', {})
        check(Path(fit.get('path', '')).resolve() == folder.resolve(), 'subset_fit_path', trial_id=identity)
        check(read(folder / 'evidence.json') == fit, 'subset_worker_evidence_matches', trial_id=identity)
        check(fit.get('purpose') == 'hypothesis_screening' and fit.get('publication_authorized') is False
              and fidelity.get('full_fidelity') is False, 'subset_scope_explicit', trial_id=identity)
        split_path = folder / 'screen_split.npz'
        check(sha(split_path) == fidelity.get('split_file_sha256'), 'subset_split_file_hash', trial_id=identity)
        with np.load(split_path, allow_pickle=False) as arrays:
            check(set(arrays.files) == {'train_idx', 'valid_idx'}, 'subset_split_contains_only_indices', trial_id=identity)
            low, inner = arrays['train_idx'], arrays['valid_idx']
        check(low.ndim == inner.ndim == 1 and low.dtype.kind in 'iu' and inner.dtype.kind in 'iu',
              'subset_indices_are_integer_vectors', trial_id=identity)
        check(len(low) > 0 and len(set(map(int, low))) == len(low) and set(map(int, low)) < train_set
              and not set(map(int, low)) & confirmation and np.array_equal(inner, valid),
              'strict_training_subset_same_validation_no_confirmation', trial_id=identity)
        low_sha = hashlib.sha256(np.asarray(low, dtype='<i8').tobytes()).hexdigest()
        check(fidelity.get('train_indices_sha256') == low_sha and fidelity.get('valid_indices_sha256') == valid_sha
              and fidelity.get('train_rows') == len(low) and fidelity.get('actual_fraction') == len(low)/len(train)
              and fidelity.get('plan_sha256') == (saved_plan or {}).get('plan_sha256'),
              'subset_fidelity_identity_matches_actual_indices', trial_id=identity)
        check(fit.get('split_hash') == canonical_sha({'plan': fidelity.get('plan_sha256'),
              'train': low_sha, 'valid': valid_sha}), 'subset_split_identity', trial_id=identity)
        if fit.get('status') == 'ok':
            check(fit.get('worker_started') is True and fit.get('training_completed') is True
                  and fit.get('actual_training_rows') == len(low)
                  and fit.get('actual_training_target_rows') == len(low)
                  and fit.get('actual_validation_rows') == len(valid)
                  and fit.get('actual_test_rows') == len(valid), 'subset_actual_worker_row_counts', trial_id=identity)
        if len(errors) == start:
            verified.append(identity)
    visible_map = {r['trial_id']: r for r in research if r.get('tool') == 'screen_hypothesis'}
    verified_results, promoted, unfulfilled = [], [], []
    for identity, result in result_map.items():
        start = len(errors)
        check(result.get('tool') == 'screen_hypothesis' and result.get('publication_authorized') is False
              and result.get('full_promotion_required') is True and result.get('full_data_quality_measured') is False
              and result.get('secondary_confirmed') is False and result.get('action') in {'promote_full', 'stop_screening'},
              'screening_result_scope', trial_id=identity)
        owned = [f for k, f in fit_map.items() if k.startswith(identity + '_')]
        check(result.get('physical_fit_attempts') == len(owned), 'screening_physical_fit_count', trial_id=identity)
        for observation in result.get('observations', []):
            check(observation.get('full_fidelity') is False, 'paired_observation_is_low_fidelity', trial_id=identity)
            identities = []
            pair = []
            for side in ('baseline', 'candidate'):
                fit = fit_map.get(observation.get(side + '_fit_id'), {})
                claimed = observation.get(side + '_identity', {})
                fid = fit.get('fidelity', {})
                parent = primary_map.get(result.get('baseline_trial_id'), {})
                expected_recipe = (canonical_sha(parent.get('effective_config')) if side == 'baseline'
                                   else result.get('candidate_sha256'))
                check(fit.get('trial_id') in verified and fit.get('status') == 'ok'
                      and claimed.get('recipe_sha256') == canonical_sha(fit.get('effective_config')) == expected_recipe
                      and claimed.get('train_indices_sha256') == fid.get('train_indices_sha256')
                      and claimed.get('valid_indices_sha256') == fid.get('valid_indices_sha256')
                      and claimed.get('seed') == SETTINGS['seed'] == fit.get('execution_settings', {}).get('seed')
                      and claimed.get('time_cap_seconds') == fit.get('execution_settings', {}).get('time_cap_seconds')
                      and claimed.get('metric') == metric and observation.get('plan_sha256') == fid.get('plan_sha256')
                      and observation.get('rung_id') == fid.get('rung_id')
                      and observation.get('train_rows') == fid.get('train_rows'),
                      'matched_pair_recipe_worker_identity', trial_id=identity, side=side)
                identities.append({k: v for k, v in claimed.items() if k != 'recipe_sha256'})
                pair.append(fit)
            check(identities[0] == identities[1], 'matched_pair_equal_rows_caps_seed_metric', trial_id=identity)
            evidence = observation.get('evidence', {})
            check(evidence.get('publication_authorized') is False and evidence.get('full_promotion_required') is True,
                  'paired_evidence_not_publication', trial_id=identity)
            if evidence.get('available') is True:
                a, b = pair[0].get('score'), pair[1].get('score')
                check(evidence.get('baseline_score') == a and evidence.get('candidate_score') == b,
                      'paired_scores_match_worker_records', trial_id=identity)
                check(isinstance(a, (int, float)) and isinstance(b, (int, float))
                      and math.isclose(evidence.get('utility_gain', math.inf), (b-a)*(-1 if metric == 'rmse' else 1),
                                       rel_tol=1e-12, abs_tol=1e-12), 'paired_gain_arithmetic', trial_id=identity)
        full_id = result.get('full_trial_id')
        if full_id is not None:
            full = primary_map.get(full_id, {})
            check(result.get('action') == 'promote_full' and full.get('purpose') == 'primary_search'
                  and canonical_sha(full.get('effective_config')) == result.get('candidate_sha256')
                  and result.get('full_training_status') == full.get('status')
                  and result.get('full_training_completed') == bool(full.get('training_completed'))
                  and result.get('full_training_rows') == full.get('actual_training_rows')
                  and full.get('split_hash') == report.get('split_hash'), 'promotion_full_recipe_identity', trial_id=identity)
            if full.get('training_completed'):
                check(full.get('actual_training_rows') == len(train), 'promotion_used_all_primary_rows', trial_id=identity)
            promoted.append(full_id)
        elif result.get('action') == 'promote_full':
            unfulfilled.append(identity)
        if result.get('observations') or owned:
            visible = visible_map.get(identity, {})
            compact = {'candidate_sha256': result.get('candidate_sha256'), 'candidate_family': result.get('candidate_family'),
                'baseline_trial_id': result.get('baseline_trial_id'), 'decision': result.get('action'),
                'reason': result.get('reason'), 'physical_fit_attempts': len(owned),
                'elapsed_seconds': result.get('elapsed_seconds'), 'full_promotion_required': True,
                'publication_authorized': False, 'rungs': [{'train_rows': r['train_rows'], **r['evidence']}
                                                          for r in result.get('observations', [])]}
            check(visible.get('screening') == compact and visible.get('status') == result.get('status')
                  and visible.get('new_training_performed') == any(r.get('training_completed') for r in owned),
                  'saved_screening_feedback_matches_source', trial_id=identity)
        if len(errors) == start:
            verified_results.append(identity)
    check(set(visible_map) <= set(verified_results), 'all_visible_screening_results_verified')
    for event in events:
        if event.get('event') != 'request':
            continue
        delivered = event.get('evidence_summary', {})
        visible = {r.get('trial_id'): r for r in delivered.get('research_result_evidence', [])}
        for identity, row in visible.items():
            if identity in visible_map or row.get('tool') == 'screen_hypothesis':
                check(identity in verified_results and delivered_subset(row, visible_map.get(identity)),
                      'delivered_screening_feedback_matches_saved', trial_id=identity, call=event.get('call'))
        for fact in delivered.get('observed_facts', []):
            identity, _, field = fact.get('fact_id', '').partition(':')
            if not identity.startswith('screen_'):
                continue
            value, provided = visible_map.get(identity, {}), visible.get(identity, {})
            parts = field.split('.')
            if parts[:2] == ['screening', 'rung']:
                parts[1] = 'rungs'
            try:
                for part in parts:
                    value = value[int(part)] if isinstance(value, list) else value[part]
                    provided = provided[int(part)] if isinstance(provided, list) else provided[part]
                ok = identity in verified_results and typed_same(value, fact.get('value')) and typed_same(value, provided)
            except (KeyError, IndexError, ValueError, TypeError):
                ok = False
            if check(ok, 'screening_fact_exact_saved_and_delivered', fact_id=fact.get('fact_id'), call=event.get('call')):
                facts.append({'call': event.get('call'), 'fact_id': fact.get('fact_id')})
    check(summary.get('physical_fit_attempts') == len(fits)
          and summary.get('successful_fits') == sum(r.get('status') == 'ok' for r in fits)
          and summary.get('hypotheses_considered') == len(results)
          and summary.get('screened_out') == sum(r.get('action') == 'stop_screening' for r in results)
          and summary.get('subset_predictions_enter_ensemble') is False,
          'screening_report_counts_and_selection_scope')
    return {'passed': not errors, 'errors': errors, 'expected': True, 'available': bool(fits),
        'verified_result_ids': sorted(set(verified_results) & set(visible_map)), 'verified_subset_fit_ids': verified,
        'verified_visible_facts': facts, 'subset_fit_attempts': len(fits),
        'successful_subset_fits': sum(r.get('status') == 'ok' for r in fits),
        'hypotheses_considered': len(results), 'promoted_full_trial_ids': promoted,
        'unfulfilled_promotion_ids': unfulfilled, 'unfulfilled_promotion_count': len(unfulfilled),
        'scope': 'Exact row indices, recipe/worker provenance, promotion links, saved inner scalar arithmetic and visible typed facts; no labels, predictions or bootstrap recomputation.'}


def integrate_screening_research_audit(research, screening):
    verified = set(screening['verified_result_ids']) if screening['passed'] else set()
    exempt, remaining = [], []
    for error in research.get('errors', []):
        allowed = error.get('trial_id') in verified and error.get('reason') in {
            'invalid_research_action_identity', 'unsupported_research_tool'}
        (exempt if allowed else remaining).append(error)
    return {**research, 'passed': not remaining and screening['passed'], 'errors': remaining,
            'independently_verified_new_screening_results': sorted(verified),
            'legacy_schema_inapplicable_to_verified_screening': exempt}


def process_identity(pid):
    try:
        fields = Path(f'/proc/{pid}/stat').read_text().rsplit(')', 1)[1].split()
        return None if fields[0] == 'Z' else {'pid': int(pid), 'start_ticks': fields[19]}
    except (FileNotFoundError, ProcessLookupError):
        return None


def active_process(record):
    identity = record.get('process')
    return identity is not None and process_identity(identity['pid']) == identity


def credential_environment(path):
    values = read(path)
    allowed = {'OPENAI_API_KEY', 'OPENAI_BASE_URL', 'OPENAI_MODEL', 'FRANKEN_LLM_PROVIDER_HEADERS'}
    require(isinstance(values, dict) and set(values) <= allowed
            and all(isinstance(v, str) and '\n' not in v and '\r' not in v for v in values.values()),
            'Credential file must contain only the supported provider ENV map')
    require(values.get('OPENAI_API_KEY', '').strip() and values.get('OPENAI_MODEL') == MODEL,
            'Missing key or wrong cheap model')
    env = {key: value for key, value in os.environ.items() if not key.startswith(('OPENAI_', 'FRANKEN_'))}
    env.update(values)
    env['PYTHONDONTWRITEBYTECODE'] = '1'
    return env


def public_provider_identity(env):
    """Same normalization as the sealed executor, without inspecting the key."""
    model = env.get('OPENAI_MODEL', '').strip()
    endpoint = env.get('OPENAI_BASE_URL', '').strip().rstrip('/')
    parsed = urllib.parse.urlsplit(endpoint)
    require(parsed.scheme in {'http', 'https'} and parsed.hostname
            and not parsed.username and not parsed.password and not parsed.query,
            'Provider endpoint must be HTTP(S) without URL credentials or query parameters')
    headers = env.get('FRANKEN_LLM_PROVIDER_HEADERS', 'none')
    require(model == MODEL and headers == 'opencode_go', 'Use the predeclared cheap Go MiMo route')
    return {'model': model, 'base_url_sha256': hashlib.sha256(endpoint.encode()).hexdigest(),
            'api_format': 'chat_completions', 'provider_headers': headers}


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    return module


def dependencies(quick, base):
    result = quick.dependencies(base)
    paths = [Path(__file__), ROOT/'scripts/prepare_v26_constructor.py',
        ROOT/'scripts/prepare_v26_holdout.py', ROOT/'tests/test_prepare_v26_holdout.py',
        ROOT/'tests/test_v26_comparison.py', ROOT/'scripts/prepare_v25_holdout.py',
        ROOT/'scripts/run_v25_subset_comparison.py', ROOT/'scripts/audit_v25_context_erratum.py',
        ROOT/'official/requirements.txt']
    paths.extend((EXPERIMENT/'data').glob('*.json'))
    paths.extend((EXPERIMENT/'data_r2').glob('*.json'))
    for receipt in (EXPERIMENT/'data/download_receipt.json',EXPERIMENT/'data_r2/download_receipt.json'):
        for row in read(receipt)['downloads']:
            require(sha(row['path'])==row['sha256'],'Original downloaded bytes changed')
            paths.append(Path(row['path']))
    result.update({str(path.resolve()): sha(path) for path in paths})
    return result


def schedule():
    order = ((0, 1, 2, 3), (2, 3, 0, 1), (3, 2, 1, 0), (1, 0, 3, 2))
    return [{'arm': ARMS[order[group*2+slot][wave]], 'case': pair[slot],
             'batch': group*4+wave, 'seed': SETTINGS['seed'], 'cpus': list(CPU_POOLS[slot])}
            for group, pair in enumerate((ORIGINALS,FRESH)) for wave in range(4) for slot in range(2)]


def selected_archive(plan, arm): return plan['archives'][arm]


def environment(plan, directory, arm, *, provider_env=None, constructor=False):
    require(arm in ARMS and plan['arm_context'][arm] == ARM_CONTEXT[arm], 'Wrong release context')
    allowed = {'PATH','HOME','LANG','LC_ALL','LD_LIBRARY_PATH','TMPDIR'}
    env = {k:v for k,v in os.environ.items() if k in allowed}
    if not constructor:
        incoming = os.environ if provider_env is None else provider_env
        env.update({k:incoming[k] for k in ('OPENAI_API_KEY','OPENAI_MODEL','OPENAI_BASE_URL')})
    env.update(FRANKEN_SECONDS='3600', FRANKEN_THREADS='8', FRANKEN_MEMORY_MB='24576',
        FRANKEN_SEED=str(SETTINGS['seed']), FRANKEN_POLICY='portfolio',
        FRANKEN_BUDGET_MODE=ARM_MODE[arm]['budget_mode'], FRANKEN_LLM_EXECUTION=ARM_MODE[arm]['execution'],
        FRANKEN_LLM='1', FRANKEN_LLM_LOOP='adaptive', FRANKEN_LLM_FEATURES='1', FRANKEN_LLM_TOOLKIT='1',
        FRANKEN_LLM_API_FORMAT='chat_completions', FRANKEN_LLM_PROVIDER_HEADERS=plan['provider']['provider_headers'],
        FRANKEN_LLM_THINKING='default', FRANKEN_REFIT='1', FRANKEN_TRIAL_SECONDS='720',
        PYTHONHASHSEED=str(SETTINGS['seed']), PYTHONNOUSERSITE='1', PYTHONDONTWRITEBYTECODE='1',
        PYTHONPYCACHEPREFIX=str(directory/'empty_pycache'), CUDA_VISIBLE_DEVICES='',
        OMP_NUM_THREADS='8', OPENBLAS_NUM_THREADS='8', MKL_NUM_THREADS='8', NUMEXPR_NUM_THREADS='8',
        HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', MPLCONFIGDIR=str(directory/'mpl_cache'))
    env.update(REQUESTED_CAPS); env.update(ARM_CONTEXT[arm]['environment'])
    require(not set(ARM_CONTEXT[arm]['unset_environment']) & env.keys(), 'Inherited context override')
    return env


def manifest_cases(path, base):
    manifest=read(path)
    require(all(sha(p)==digest for p,digest in manifest['source_manifests'].items()),'Source manifest changed')
    entries = manifest['cases']
    require(set(entries) == set(CASES), 'Exactly4 preregistered cases required')
    result = {}
    for name in CASES:
        entry = entries[name]; directory = Path(entry['case_directory']).resolve(); meta = entry['metadata']
        public = read(directory/'metadata.json')
        require(directory.name == name and meta['name'] == public['name'] == name, 'Case identity differs')
        require(all(meta.get(k) == public.get(k) for k in ('task_type','metric','target','id_columns')), 'Task schema differs')
        expected = 'classification' if name in (ORIGINALS[1], FRESH[1]) else 'regression'
        require(meta['task_type'] == expected and meta['metric'] == ('macro_f1' if expected == 'classification' else 'rmse'), 'Wrong task type')
        base.scoring.validate_metadata(meta)
        inputs = {rel:sha(directory/rel) for rel in base.automl.INPUT_FILES}
        require(inputs == entry['input_sha256'], 'Input hash differs')
        exposed = meta.get('audit_labels_previously_revealed') is True or meta.get('split',{}).get('audit_labels_previously_revealed') is True
        require(exposed == (name in ORIGINALS), 'Incorrect prior exposure status')
        labels = Path(entry['evaluator_path']).resolve()
        require(not labels.is_relative_to(directory) and sha(labels) == entry['evaluator_sha256'], 'Evaluator separation/hash differs')
        result[name] = {'path':str(directory),'metadata':meta,'input_sha256':inputs,
            'evaluator_path':str(labels),'evaluator_sha256':entry['evaluator_sha256'],'diagnostic_original':name in ORIGINALS}
    return result


def constructor_contracts(path, archives, cases):
    data = read(path)
    require(set(data) == set(ARMS), 'All4 archive constructors required')
    for arm in ARMS:
        require(set(data[arm]) == set(CASES), 'All4 task constructors required')
        for name in CASES:
            row = data[arm][name]; report = read(row['path'])
            require(sha(row['path']) == row['sha256'], 'Constructor report changed')
            require(report['archive_sha256'] == archives[arm]['sha256'] and report['input_sha256'] == cases[name]['input_sha256'], 'Constructor source/data differs')
            require(report['worker_sha256'] == sha(ROOT/'scripts/prepare_v26_constructor.py') and
                report['models_fitted'] == report['provider_calls'] == 0 and report['outer_labels_read'] is False, 'Constructor scope differs')
            require(report['source_files'] == archives[arm]['source_files'], 'Constructor source inventory differs')
            common = report['common_split']; split = read(common['path'])
            require(sha(common['path']) == common['sha256'], 'Constructor indices changed')
            require(split['seed'] == SETTINGS['seed'] and split['source_train_sha256'] == cases[name]['input_sha256']['data/train.csv'], 'Constructor seed/input differs')
            indices = [split[k] for k in ('train_indices','valid_indices','confirmation_indices','excluded_indices')]
            flat = sum(indices,[])
            require(indices[0] and indices[1] and all(type(i) is int and i>=0 for i in flat)
                    and sorted(flat) == list(range(report['canonical_metadata']['train_rows'])), 'Invalid constructor partition')
            actual = hashlib.sha256(b''.join(struct.pack('<'+str(len(v))+'q',*v) for v in indices[:3])).hexdigest()
            require(actual == common['engine_split_hash'], 'Constructor split hash mismatch')
            config, limits = report['effective_config'], report['planner_limits']
            require(all(config.get(k)==v for k,v in {'seconds':3600,'threads':8,'seed':20261028,'policy':'portfolio','llm':True,'llm_features':True,'refit':True}.items()), 'Effective shared settings differ')
            require(config.get('memory_mb') == 24576 and limits['max_calls'] == 1000, 'Resource/API settings differ')
            require(config['max_trials'] == (200 if arm in ARMS[:2] else 10000)
                and limits['max_output_tokens'] == (1000000 if arm in ARMS[:2] else 16000000), 'Unexpected legacy effective cap')
            if arm != ARMS[0]:
                require(config['max_secondary_fits'] == (8 if arm == 'v22' else 40000), 'Unexpected secondary cap')
            if arm in ARMS[2:]: require(config['llm_execution'] == 'async' and config['budget_mode'] == 'time', 'Wrong modern execution mode')
            # Only canonical identity/output fields must agree; version-specific feature count may differ.
            require(all(report['canonical_metadata'][k] == cases[name]['metadata'][k] for k in
                ('task_type','metric','target','id_columns','train_rows','test_rows')), 'Constructor task identity differs')
    return data


def prepare(args):
    _,base = helpers(); cases = manifest_cases(args.manifest, base)
    archives = archive_records(args.candidate, args.candidate_sha256)
    args.output.mkdir(parents=True,exist_ok=False)
    base.write_new(args.output/'started.json', {'manifest_sha256':sha(args.manifest), 'archives':archives,
        'settings':SETTINGS,'arm_mode':ARM_MODE,'requested_caps':REQUESTED_CAPS,'outer_labels_read':False})
    plan = {'arm_context':ARM_CONTEXT,'provider':{'provider_headers':'opencode_go'}}; contracts={}
    for arm, archive in archives.items():
        source = args.output/'source'/arm; source.mkdir(parents=True)
        for name,content in archive_files(archive['path']).items(): (source/name).write_bytes(content)
        contracts[arm]={}
        for name,case in cases.items():
            request = {'source':str(source.resolve()),'source_files':archive['source_files'],
                'case':name,'arm':arm,'case_directory':case['path'],'seed':SETTINGS['seed'],
                'archive_sha256':archive['sha256'],'input_sha256':case['input_sha256'],
                'probe':str((args.output/'probes'/arm/name).resolve()),
                'output':str((args.output/'contracts'/arm/name).resolve())}
            request_path=args.output/f'{arm}__{name}.request.json'; base.write_new(request_path,request)
            env=environment(plan,args.output/arm/name,arm,constructor=True)
            # Construction performs no numerical fit. Avoid BLAS initialization competing with active experiments.
            env.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1')
            with request_path.with_suffix('.log').open('x') as stream:
                result=subprocess.run([sys.executable,str(ROOT/'scripts/prepare_v26_constructor.py'),
                    '--request',str(request_path.resolve())],env=env,cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT,timeout=240)
            require(result.returncode==0,'Constructor failed; preserve log '+str(request_path))
            path=Path(request['output'])/'constructor.json';contracts[arm][name]={'path':str(path),'sha256':sha(path)}
    base.write_new(args.output/'contracts.json',contracts)
    constructor_contracts(args.output/'contracts.json',archives,cases)
    print(json.dumps({'contracts':str(args.output/'contracts.json'),'sha256':sha(args.output/'contracts.json'),'fits':0,'api':0}))
    return 0


def archive_records(candidate, candidate_sha):
    require(sha(candidate)==candidate_sha and candidate_sha not in {v[1] for v in ARCHIVE_PINS.values()},'Candidate hash differs or duplicates control')
    rows={**ARCHIVE_PINS,'v26':(str(candidate),candidate_sha)}
    result={}
    for arm,(path,digest) in rows.items():
        path=Path(path).resolve(); require(sha(path)==digest,'Archive hash differs: '+arm)
        files=archive_files(path)
        result[arm]={'path':str(path),'sha256':digest,'source_files':{name:hashlib.sha256(value).hexdigest() for name,value in files.items()}}
    return result


def freeze(args):
    quick,base=helpers(); require(not args.output.exists(),'New immutable directory required')
    provider=public_provider_identity(credential_environment(args.credentials_env_file))
    base.verify_runtime(args.runtime_seal)
    require(Path(read(args.runtime_seal)['base_venv']).resolve()==Path(sys.prefix).resolve(),'Wrong interpreter environment')
    archives=archive_records(args.candidate,args.candidate_sha256);cases=manifest_cases(args.manifest,base)
    contracts=constructor_contracts(args.contracts,archives,cases)
    plan={'schema_version':1,'purpose':PURPOSE,'settings':SETTINGS,'arm_mode':ARM_MODE,
        'arm_context':ARM_CONTEXT,'requested_caps':REQUESTED_CAPS,'cases':cases,'archives':archives,
        'contracts':contracts,'contracts_path':str(args.contracts.resolve()),'contracts_sha256':sha(args.contracts),
        'manifest':str(args.manifest.resolve()),'manifest_sha256':sha(args.manifest),
        'schedule':schedule(),'attempt_count':16,'concurrency':2,'cpu_pools':[list(p) for p in CPU_POOLS],
        'provider':provider,'runtime_seal':{'path':str(args.runtime_seal.resolve()),'sha256':sha(args.runtime_seal)},
        'python_binary_sha256':sha(sys.executable),'dependency_sha256':dependencies(quick,base),
        'host_at_freeze':resource_preflight(),'created_utc':base.legacy.utc(),
        'no_retry':True,'model_fallback':False,'credentials_saved':False,'selected_llm_weight_required':False,
        'global_selection_rule':SELECTION_RULE,
        'limitations':LIMITATIONS}
    args.output.mkdir(parents=True);base.write_new(args.output/'comparison_plan.json',plan)
    print(json.dumps({'protocol':str(args.output/'comparison_plan.json'),'sha256':sha(args.output/'comparison_plan.json'),'fits_started':False}))
    return 0


def verify(path, *, require_candidate=True, full_runtime=False):
    plan=read(path);quick,base=helpers()
    expected={'schema_version':1,'purpose':PURPOSE,'settings':SETTINGS,'arm_mode':ARM_MODE,
        'arm_context':ARM_CONTEXT,'requested_caps':REQUESTED_CAPS,'schedule':schedule(),
        'attempt_count':16,'concurrency':2,'cpu_pools':[list(p) for p in CPU_POOLS],
        'no_retry':True,'model_fallback':False,'credentials_saved':False,'selected_llm_weight_required':False,
        'global_selection_rule':SELECTION_RULE,'limitations':LIMITATIONS}
    require(all(plan.get(k)==v for k,v in expected.items()),'Frozen design changed')
    require(plan['dependency_sha256']==dependencies(quick,base),'Executor dependency changed')
    require(sha(plan['manifest'])==plan['manifest_sha256'] and manifest_cases(plan['manifest'],base)==plan['cases'],'Data seal changed')
    archives=archive_records(plan['archives']['v26']['path'],plan['archives']['v26']['sha256'])
    require(archives==plan['archives'],'Archive inventory changed')
    require(sha(plan['contracts_path'])==plan['contracts_sha256'] and constructor_contracts(plan['contracts_path'],archives,plan['cases'])==plan['contracts'],'Constructor seal changed')
    require(sha(sys.executable)==plan['python_binary_sha256'],'Python binary changed')
    require(sha(plan['runtime_seal']['path'])==plan['runtime_seal']['sha256'],'Runtime seal changed')
    require(plan['provider']['model']==MODEL and plan['provider']['provider_headers']=='opencode_go','Provider differs')
    if full_runtime:base.verify_runtime(plan['runtime_seal']['path'])
    return plan,base


def treatment_audit(trials, events, llm_audit):
    trained = {r['trial_id']:r for r in trials if r.get('origin')=='llm'
        and r.get('status')=='ok' and r.get('worker_started') is True and r.get('training_completed') is True}
    replayed = {r['trial_id'] for r in llm_audit.get('trained_claim_replay',[]) if r.get('passed') is True}
    eligible = set(trained)&replayed
    requests = [r for r in events if r.get('event')=='request']
    responses = {(r.get('call'),r.get('request_sha256')) for r in events
        if r.get('event')=='response' and r.get('status')=='ok' and r.get('response_model') and r.get('response')}
    feedback=[]
    for request in requests:
        if (request.get('call'),request.get('request_sha256')) not in responses:continue
        for visible in request.get('evidence_summary',{}).get('trial_evidence',[]):
            record=trained.get(visible.get('trial_id'))
            if record is None or record['trial_id'] not in eligible:continue
            keys=[k for k in ('status','score','utility') if k in visible]
            if not keys or any(not typed_same(visible[k],record.get(k)) for k in keys):continue
            measured=[visible[k] for k in ('score','utility') if k in visible]
            if not any(type(value) in (int,float) and math.isfinite(value) for value in measured):continue
            source_call=(record.get('evidence_audit') or {}).get('call')
            if type(source_call) is not int or type(request.get('call')) is not int or request['call']<=source_call:continue
            feedback.append({'trial_id':record['trial_id'],'call':request['call'],'source_call':source_call,
                             'purpose':request.get('purpose'),'request_sha256':request['request_sha256']})
    gates={'valid_provider_response':llm_audit.get('provider_success_observed') is True,
           'executed_provenance_verified_llm_proposal':bool(eligible),
           'measured_llm_outcome_delivered_to_later_valid_response':bool(feedback)}
    return {'passed':all(gates.values()),'gates':gates,'executed_llm_trial_ids':sorted(eligible),'feedback_cycles':feedback,
        'selected_llm_weight_required':False,'novel_relative_to_observed_builtins':llm_audit.get('novel_relative_to_observed_builtin_trials',0)}


def context_audit(arm, env, usage, events, planner_source):
    old=load_module('_v26_frozen_context_checks',ROOT/'scripts/run_v25_subset_comparison.py')
    if arm in ARMS[:2]:return old.context_audit('baseline_v24',env,usage,events)
    erratum=load_module('_v26_context_schema_contract',ROOT/'scripts/audit_v25_context_erratum.py')
    result=erratum.audit_context(old,env,usage,events,planner_source)
    corrected=result['corrected_context_audit']
    corrected['initial_event_source_contract']=result['source_contract']
    corrected['initial_configuration_budget_absent']=result['initial_configuration_budget_absent']
    return corrected


def publication_audit(task, work, report, runtime, case):
    """Bind selected trained fits to the publication, independently of refit status."""
    errors=[]
    def check(condition,reason):
        if not condition:errors.append(reason)
    inspected=runtime.get('submission_provenance') or {}
    saved=work/'submission_state.json'
    state=read(saved) if saved.is_file() else {}
    members=state.get('members') or []
    selection=(report.get('selection') or {}).get('members') or []
    csv=task/'submission.csv'
    check(state.get('schema_version')==1 and state.get('state_sha256')==canonical_sha({k:v for k,v in state.items() if k!='state_sha256'}),
          'saved_publication_state_checksum')
    shared=('run_id','source','trained_prediction','artifact_path','csv_bytes','csv_sha256','refits_successful','full_refit_complete')
    check(inspected.get('verified') is True and inspected.get('submission_ready') is True
          and inspected.get('reason')=='ok' and all(k in state and inspected.get(k)==state[k] for k in shared)
          and inspected.get('selected_trial_ids')==[m.get('trial_id') for m in members]
          and inspected.get('selected_models')==len(members),'runtime_projection_matches_saved_publication')
    check(state.get('artifact_path')==str(csv.resolve()),'publication_path_within_current_task')
    check(state.get('trained_prediction') is True and state.get('source') in
          {'selected_validation_models','full_data_refit'},'trained_source_not_prior')
    check(csv.is_file() and state.get('csv_sha256')==sha(csv) and state.get('csv_bytes')==csv.stat().st_size,
          'publication_csv_hash_and_length')
    check(state.get('rows')==case['metadata']['test_rows'] and state.get('columns')==case['metadata']['output_columns'],
          'publication_shape_signature')
    check(bool(members) and len({m.get('trial_id') for m in members})==len(members),'unique_nonempty_selected_fits')
    try:
        weights=[float(m['weight']) for m in members]
        check(all(math.isfinite(v) and v>0 for v in weights) and abs(sum(weights)-1)<1e-8,'valid_selected_weights')
        check({m['trial_id']:m['weight'] for m in members}=={m['trial_id']:m['weight'] for m in selection},
              'publication_composition_equals_final_selection')
    except (TypeError,ValueError,KeyError):check(False,'invalid_member_signature')
    checked=[]
    for member in members:
        identity=member.get('trial_id');full=member.get('full_data_refit')
        if not isinstance(identity,str) or Path(identity).name!=identity or type(full) is not bool:
            check(False,'invalid_member_id_or_scope');continue
        folder=work/('refits' if full else 'trials')/('refit_'+identity if full else identity)
        evidence=folder/'evidence.json'
        if not evidence.is_file():check(False,'missing_fit_evidence');continue
        record=read(evidence)
        check(sha(evidence)==member.get('fit_evidence_sha256'),'selected_fit_evidence_hash')
        check(record.get('status')=='ok' and record.get('worker_started') is True and
              record.get('training_completed') is True and Path(record.get('path','')).resolve()==folder.resolve(),
              'selected_successful_fit_identity')
        check(record.get('purpose','primary_search')==('full_refit' if full else 'primary_search'),
              'selected_full_or_primary_scope_never_screening')
        if full:
            check(record.get('actual_training_rows')==case['metadata']['train_rows'] and
                  record.get('actual_validation_rows')==0,'refit_actual_full_training_rows')
            if 'refit_completion' in record:check(record['refit_completion'].get('complete') is True,'full_refit_capacity')
        checked.append({'trial_id':identity,'full_refit':full,'evidence_sha256':sha(evidence)})
    complete=bool(members) and all(m.get('full_data_refit') is True for m in members)
    check(state.get('full_refit_complete') is complete,'truthful_refit_completion_flag')
    check((state.get('source')=='full_data_refit') is complete,'publication_source_matches_refit_scope')
    refit_plan=read(work/'refit_plan.json') if (work/'refit_plan.json').is_file() else {}
    if not complete:
        check(all(m.get('full_data_refit') is False for m in members),'fallback_retains_whole_validation_composition')
        check(refit_plan.get('status')=='validation_models_fallback_no_complete_selection',
              'fallback_reason_explicit_in_saved_refit_plan')
    return {'passed':not errors,'errors':errors,'full_refit_complete':complete,
        'trained_validation_fallback':not complete,'fallback_reason':refit_plan.get('status') if not complete else None,
        'refit_plan':refit_plan,'verified_members':checked,
        'scope':'Exact selected-fit evidence hashes and publication CSV/state/shape; validation-trained fallback is not a complete refit.'}


def agent_evidence(directory, job, plan, base):
    arm,name=job['arm'],job['case']
    contract=read(plan['contracts'][arm][name]['path'])
    projected=copy.deepcopy(plan)
    projected['archives']={'current':selected_archive(plan,arm)}
    projected['cases'][name]['common_split']=contract['common_split']
    config_pre=contract['effective_config'];limits=contract['planner_limits']
    projected['settings'].update(trials=config_pre['max_trials'],llm_max_calls=limits['max_calls'],
        llm_max_tokens=limits['max_output_tokens'],secondary_fits=config_pre.get('max_secondary_fits',0))
    audit=base.agent_evidence(directory,{**job,'arm':'optuna_llm'},projected)
    checks=audit['checks'];checks.pop('optuna_enabled',None)
    checks.pop('full_refit_complete',None)
    if arm=='v19_runtimefix':checks.pop('secondary_fit_cap',None)
    report,usage=audit['report'],audit['activity']['llm_usage']
    work=base.safe_work(report,directory/'task');config=base.optional_json(work/'config.json',{})
    trials=base.optional_json(work/'trials.json',[]);events=base.legacy.jsonl(work/'llm_events.jsonl')
    publication=publication_audit(directory/'task',work,report,audit['runtime'],plan['cases'][name])
    checks['trained_publication_provenance']=publication['passed'];audit['publication_audit']=publication
    context=context_audit(arm,read(directory/'environment.json'),usage,events,(directory/'task/frankenml_llm.py').read_text())
    screen=screening_audit(work,report,trials,events,base.optional_json(work/'research_results.json',[]),
        read(contract['common_split']['path']),plan['cases'][name]['metadata']['metric'],expected=arm in ARMS[2:])
    audit['research_audit']=integrate_screening_research_audit(audit['research_audit'],screen)
    checks.update(release_context_policy=context['passed'],subset_screening_integrity=screen['passed'],
        research_evidence_integrity=audit['research_audit']['passed'],portfolio_policy=report.get('policy')=='portfolio',
        exact_frozen_constructor_config=config==config_pre)
    if arm in ARMS[2:]:
        checks.update(time_budget_mode=config.get('budget_mode')=='time' and usage.get('budget_mode')=='time',
            asynchronous_execution=config.get('llm_execution')=='async')
    audit.update(context_audit=context,screening_audit=screen,
                 llm_treatment_audit=treatment_audit(trials,events,audit['llm_audit']))
    audit['activity'].update(trained_llm_trials=audit['llm_audit'].get('trained_llm_trials',0),
        actual_llm_treatment=audit['llm_treatment_audit'],
        trained_llm_treatment_received=audit['llm_treatment_audit']['passed'],
        effective_config=config,effective_planner_limits={k:usage.get(k) for k in limits},
        requested_caps=REQUESTED_CAPS,arm_mode=ARM_MODE[arm],context_admission=context,
        screening_summary=report.get('screening'),budget_control=report.get('time_budget'),publication=publication)
    return audit


def normalized_gain(current, control, metric):
    if not (current.get('passed') is True and control.get('passed') is True):
        return {'available':False,'gain':None,'reason':'failed_or_missing_metric'}
    left=current['outer_metrics'][metric];right=control['outer_metrics'][metric]
    if metric=='macro_f1':left,right=1-left,1-right
    require(math.isfinite(left) and math.isfinite(right) and left>=0 and right>=0,'Invalid error scale')
    gain=(right-left)/max(right,1e-12)
    return {'available':True,'gain':gain,'error':left,'control_error':right,
            'outcome':'win' if gain>1e-12 else 'loss' if gain < -1e-12 else 'tie'}


def diagnostic_scoring_allowed(receipt, evidence):
    essential=('report_exists','runtime_exists','source_exact_archive','input_exact_manifest',
               'submission_verified','runtime_prediction_hash','prediction_contract','trained_publication_provenance')
    return (all(receipt.get('checks',{}).get(k) is True for k in essential)
            and evidence.get('publication_audit',{}).get('passed') is True)


def global_selection(rows):
    require(len(rows)==4 and {r['case'] for r in rows}==set(CASES),'All4 tasks required for global selection')
    versions={}
    for arm in ARMS:
        technical=all(row['arms'][arm].get('passed') is True for row in rows)
        treatment=all((row['arms'][arm].get('activity') or {}).get('actual_llm_treatment',{}).get('passed') is True for row in rows)
        gains=[row['normalized_error_gain_vs_v25'][arm] for row in rows]
        aggregate=sum(g['gain'] for g in gains)/4 if all(g['available'] for g in gains) else None
        versions[arm]={'all_cases_technical_pass':technical,'all_cases_actual_llm_and_feedback':treatment,
            'eligible':technical and treatment and aggregate is not None,'mean_normalized_error_gain_vs_v25':aggregate}
    positive={a:r['mean_normalized_error_gain_vs_v25'] for a,r in versions.items()
              if a!=CONTROL and r['eligible'] and r['mean_normalized_error_gain_vs_v25']>1e-12}
    best=max(positive.values(),default=None)
    winners=[a for a,value in positive.items() if abs(value-best)<=1e-12] if best is not None else []
    recommended=next((a for a in RECOMMENDATION_PRIORITY if a in winners),None)
    if recommended is None and versions[CONTROL]['eligible']:recommended=CONTROL
    return {'versions':versions,'global_winners':winners,'single_winner':winners[0] if len(winners)==1 else None,
        'recommended_arm':recommended,'recommendation_reason':('positive_global_gain_fixed_tie_priority' if winners
            else 'retain_eligible_control_no_validated_positive_improvement' if recommended else 'no_eligible_recommendation'),
        'decision':'positive_global_gain_eligible' if winners else 'no_eligible_positive_global_winner',
        'per_dataset_routing':False,'selection_llm_lineage_weight_requirement':False}


def run(args):
    import fcntl
    require(args.arm in ARMS and args.case in CASES, 'Attempt outside declared design')
    root = args.protocol.resolve().parent
    with (root / f'.cpu_pool_{CASES.index(args.case) % 2}.lock').open('a') as lease:
        fcntl.flock(lease.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        plan, base = verify(args.protocol, require_candidate=True)
        require(base.legacy.provider_identity(require_key=True) == plan['provider'], 'Live provider differs from frozen cheap route')
        job = next(j for j in plan['schedule'] if j['arm'] == args.arm and j['case'] == args.case)
        directory = root / 'runs' / base.job_id(job)
        directory.mkdir(parents=True, exist_ok=False)
        started = time.monotonic()
        base.write_new(directory / 'attempt_started.json', {'job': job, 'plan_sha256': sha(args.protocol),
            'started_utc': base.legacy.utc(), 'attempt': 1, 'retry': False, 'wall_limit_seconds': SETTINGS['seconds'],
            'archive': selected_archive(plan, job['arm']), 'context_policy': plan['arm_context'][job['arm']],
            'outer_labels_opened': False})
        resource, audit, checks, error = {}, {}, {}, None
        target = directory / 'task'
        prediction = target / 'submission.csv'
        try:
            target.mkdir()
            case = plan['cases'][job['case']]
            for relative in base.legacy.INPUTS:
                dest = target / relative
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(Path(case['path']) / relative, dest)
            for name, content in archive_files(selected_archive(plan, job['arm'])['path']).items():
                (target / name).write_bytes(content)
            env = environment(plan, directory, job['arm'])
            base.write_new(directory / 'environment.json', {k: v for k, v in env.items()
                if k.startswith(('FRANKEN_', 'OMP_', 'OPENBLAS_', 'MKL_', 'NUMEXPR_', 'PYTHON'))})
            command = ['taskset', '-c', ','.join(map(str, job['cpus'])), sys.executable, 'solution.py', 'task.md']
            resource = base.supervise(command, target, env, directory / 'launch.log',
                                      started + SETTINGS['seconds'], job['cpus'], SETTINGS['memory_mb'])
            base.write_new(directory / 'resource_usage.json', {**resource, 'execution_wall_seconds': time.monotonic() - started})
            audit = agent_evidence(directory, job, plan, base)
            checks.update(audit['checks'])
            base.scoring.prediction_frame(prediction, case)
            checks['prediction_contract'] = True
        except Exception as exc:
            error = base.safe_error(exc)
        checks.update(exit_zero=resource.get('returncode') == 0, shared_deadline=resource.get('deadline_exceeded') is False,
            aggregate_rss=resource.get('memory_exceeded') is False,
            resources_enforced=resource.get('samples', 0) > 0 and resource.get('resource_violation') is None,
            cpu_affinity=resource.get('affinity_verified') is True, all_audits_completed=error is None)
        base.write_new(directory / 'evidence.json', audit)
        receipt = {'schema_version': 1, 'completed': True, 'completed_utc': base.legacy.utc(), 'job': job,
            'plan_sha256': sha(args.protocol), 'archive': selected_archive(plan, job['arm']),
            'checks': checks, 'passed': all(checks.values()), 'failure_retained': not all(checks.values()),
            'error': error, 'resource_usage': resource, 'wall_seconds_including_audit': time.monotonic() - started,
            'prediction_path': str(prediction), 'prediction_sha256': sha(prediction) if prediction.is_file() else None,
            'artifact_sha256': base.artifacts(directory), 'outer_labels_opened': False, 'retry_or_fallback': False}
        base.write_new(directory / 'harness_receipt.json', receipt)
        print(json.dumps({'job': base.job_id(job), 'technical_pass': receipt['passed'], 'error': error}))
        return 0 if receipt['passed'] else 1


def completed(protocol, plan, base):
    outcomes = base.completed(protocol, plan)
    for key, saved in outcomes.items():
        job = saved['receipt']['job']
        require(saved['receipt']['archive'] == selected_archive(plan, job['arm']), 'Attempt release differs: ' + key)
    return outcomes


def suite(args):
    import fcntl
    root = args.protocol.resolve().parent
    with (root / '.suite.lock').open('a') as lease:
        fcntl.flock(lease.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        plan, base = verify(args.protocol, require_candidate=True, full_runtime=True)
        require(base.legacy.provider_identity(require_key=True) == plan['provider'],
                'Suite provider differs from the frozen credential envmap; no attempts started')
        require(args.phase == 'all', 'Only the entire predeclared cohort can launch')
        phase_arms = ARMS
        started_path = root / f'{args.phase}_phase_started.json'
        if started_path.exists():
            require(args.resume and read(started_path)['plan_sha256'] == sha(args.protocol), 'Use resume for an already started phase')
        else:
            base.write_new(started_path, {'started_utc': base.legacy.utc(), 'plan_sha256': sha(args.protocol),
                                         'phase': args.phase, 'outer_labels_opened': False})
        (root / 'launch_records').mkdir(exist_ok=True)
        jobs = [job for job in plan['schedule'] if job['arm'] in phase_arms]
        for batch in sorted({job['batch'] for job in jobs}):
            pending = []
            for job in [j for j in jobs if j['batch'] == batch]:
                directory = root / 'runs' / base.job_id(job)
                receipt = directory / 'harness_receipt.json'
                launch_path = root / 'launch_records' / (base.job_id(job).replace('/', '__') + '.json')
                if receipt.exists():
                    require(read(receipt).get('completed') is True, 'Incomplete final attempt receipt')
                    continue
                if launch_path.exists():
                    while active_process(read(launch_path)):
                        time.sleep(1)
                    require(receipt.exists() and read(receipt).get('completed') is True,
                            'Interrupted attempt lacks receipt; no automatic retry: ' + base.job_id(job))
                    continue
                require(not directory.exists(), 'Unregistered partial attempt; no automatic retry')
                intent = launch_path.with_suffix('.intent.json')
                require(not intent.exists(), 'Unresolved launch intent; no automatic retry')
                pending.append((job, launch_path, intent))
            if pending:
                resource_preflight(len(pending))
            active = []
            for job, launch_path, intent in pending:
                base.write_new(intent, {'job': job, 'plan_sha256': sha(args.protocol), 'created_utc': base.legacy.utc()})
                command = [sys.executable, str(Path(__file__).resolve()), 'run', '--protocol', str(args.protocol.resolve()),
                           '--arm', job['arm'], '--case', job['case']]
                process = subprocess.Popen(command, cwd=ROOT, start_new_session=True, stdin=subprocess.DEVNULL)
                base.write_new(launch_path, {'job': job, 'process': process_identity(process.pid),
                                            'plan_sha256': sha(args.protocol), 'started_utc': base.legacy.utc()})
                active.append((job, process))
            for job, process in active:
                code = process.wait()
                path = root / 'runs' / base.job_id(job) / 'harness_receipt.json'
                require(path.exists() and read(path).get('completed') is True,
                        f'Attempt exited {code} without receipt; no automatic retry: {base.job_id(job)}')
        partial = {**plan, 'schedule': jobs, 'attempt_count': len(jobs)}
        completed(args.protocol, partial, base)
        phase_done = root / f'{args.phase}_phase_completed.json'
        if not phase_done.exists():
            base.write_new(phase_done, {'completed_utc': base.legacy.utc(), 'attempt_count': len(jobs),
                                       'all_phase_attempts_completed': True, 'outer_labels_opened': False})
        if args.phase == 'baseline':
            print(json.dumps({'phase': 'baseline', 'attempts_completed': len(jobs), 'outer_evaluated': False}))
            return 0
        completed(args.protocol, plan, base)
        if (root / 'comparison.json').exists():
            require(read(root / 'comparison.json')['plan_sha256'] == sha(args.protocol), 'Prior comparison differs')
            print(json.dumps({'completed': True, 'rescored': False}))
            return 0
        return evaluate(args)


def launch(args):
    import fcntl
    root = args.protocol.resolve().parent
    plan, base = verify(args.protocol, require_candidate=True)
    env = credential_environment(args.credentials_env_file)
    require(public_provider_identity(env) == plan['provider'],
            'Credential envmap provider differs from frozen protocol; no process or attempt started')
    with (root / '.launch.lock').open('a') as lease:
        fcntl.flock(lease.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        records = sorted(root.glob('detached_launch_*.json'))
        require(not any(active_process(read(path)) for path in records), 'A detached phase is already active')
        require(not (root / 'evaluation_started.json').exists(), 'An external evaluation was already attempted')
        command = [sys.executable, str(Path(__file__).resolve()), 'suite', '--protocol', str(args.protocol.resolve()), '--phase', args.phase]
        if args.resume:
            command.append('--resume')
        index = len(records)
        with (root / f'detached_{index:03d}.log').open('xb') as log:
            process = subprocess.Popen(command, cwd=ROOT, env=env, start_new_session=True,
                                       stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)
        base.write_new(root / f'detached_launch_{index:03d}.json', {'process': process_identity(process.pid),
            'plan_sha256': sha(args.protocol), 'phase': args.phase, 'started_utc': base.legacy.utc(),
            'resume': bool(args.resume), 'credentials_saved': False})
        print(json.dumps({'detached': True, 'pid': process.pid, 'phase': args.phase,
                          'automatic_evaluation_after_all_sixteen': args.phase != 'baseline'}))
    return 0


def evaluate(args):
    plan, base = verify(args.protocol, require_candidate=True, full_runtime=True)
    outcomes = completed(args.protocol, plan, base)
    root = args.protocol.resolve().parent
    base.write_new(root / 'evaluation_started.json', {'plan_sha256': sha(args.protocol),
        'archive_sha256': {a: plan['archives'][a]['sha256'] for a in ARMS}, 'started_utc': base.legacy.utc(),
        'all_sixteen_attempts_completed_before_labels': True,
        'receipt_sha256': {key: value['receipt_sha256'] for key, value in outcomes.items()}})
    import numpy as np
    import pandas as pd
    rows = []
    for name in CASES:
        case = plan['cases'][name]
        meta = case['metadata']
        row = {'case': name, 'metric': meta['metric'],
               'scope': 'previously exposed diagnostic' if name in ORIGINALS else 'preregistered new task', 'arms': {}}
        outer_error = None
        try:
            with np.load(case['evaluator_path'], allow_pickle=False) as labels:
                truth, ids = labels['y_true'], labels['row_ids'].astype(str)
            train = pd.read_csv(Path(case['path']) / 'data/train.csv')
        except Exception as exc:
            outer_error = base.safe_error(exc)
        for arm in ARMS:
            saved = outcomes[arm + '/' + name]
            receipt, evidence = saved['receipt'], saved['evidence']
            result = {'passed_pre_outer': receipt['passed'], 'outer_metrics': {}, 'error': outer_error,
                'failure': receipt['error'], 'failed_checks': [key for key, value in receipt['checks'].items() if not value],
                'activity': evidence.get('activity'), 'split': evidence.get('split'),
                'trial_failures': evidence.get('trial_failures'), 'resource_usage': receipt['resource_usage'],
                'receipt_sha256': saved['receipt_sha256'], 'prediction_sha256': receipt['prediction_sha256']}
            diagnostic_allowed=diagnostic_scoring_allowed(receipt,evidence)
            result['diagnostic_scoring_allowed']=diagnostic_allowed
            if diagnostic_allowed and outer_error is None:
                try:
                    pred, test, _, columns = base.scoring.prediction_frame(receipt['prediction_path'], case)
                    require(np.array_equal(test[meta['id_columns'][0]].astype(str).to_numpy(), ids), 'External evaluator IDs differ')
                    result['outer_metrics'] = base.scoring.metric_values(meta, truth, pred[columns].to_numpy(), train, test)
                    require(all(math.isfinite(value) for value in result['outer_metrics'].values()), 'Nonfinite external metric')
                except Exception as exc:
                    result['error'] = base.safe_error(exc)
            result['passed'] = receipt['passed'] and result['error'] is None and meta['metric'] in result['outer_metrics']
            qualified=result['passed'] and (evidence.get('activity') or {}).get('actual_llm_treatment',{}).get('passed') is True
            result['metrics_status']=('qualified_live_llm' if qualified else 'diagnostic_unqualified') if result['outer_metrics'] else 'unavailable'
            row['arms'][arm] = result
        row['normalized_error_gain_vs_v25'] = {arm: normalized_gain(row['arms'][arm], row['arms'][CONTROL], meta['metric']) for arm in ARMS}
        rows.append(row)
    output = {'schema_version': 1, 'purpose': PURPOSE, 'plan_sha256': sha(args.protocol),
        'archive_sha256': {a: plan['archives'][a]['sha256'] for a in ARMS}, 'attempt_count': 16,
        'all_sixteen_attempts_completed_before_labels': True, 'cases': rows, 'settings': SETTINGS,
        'arm_context': ARM_CONTEXT,
        'passed_attempts': sum(r['passed'] for row in rows for r in row['arms'].values()),
        'limitations': LIMITATIONS, 'quality_gain_required': False}
    output['global_selection'] = global_selection(rows)
    base.write_new(root / 'comparison.json', output)
    print(json.dumps({'comparison': str(root / 'comparison.json'), 'passed_attempts': output['passed_attempts']}))
    return 0 if output['passed_attempts'] == 16 else 1


def main():
    parser=argparse.ArgumentParser(description=__doc__);sub=parser.add_subparsers(dest='command',required=True)
    for command in ('prepare','freeze'):
        p=sub.add_parser(command)
        p.add_argument('--manifest',type=Path,required=True);p.add_argument('--candidate',type=Path,required=True)
        p.add_argument('--candidate-sha256',required=True);p.add_argument('--output',type=Path,required=True)
        if command=='freeze':
            p.add_argument('--contracts',type=Path,required=True)
            p.add_argument('--runtime-seal',type=Path,required=True)
            p.add_argument('--credentials-env-file',type=Path,required=True)
    for command in ('verify','run','suite','launch','evaluate'):
        p=sub.add_parser(command);p.add_argument('--protocol',type=Path,required=True)
        if command=='run':p.add_argument('--arm',choices=ARMS,required=True);p.add_argument('--case',choices=CASES,required=True)
        if command in ('suite','launch'):
            p.add_argument('--phase',choices=['all'],default='all');p.add_argument('--resume',action='store_true')
        if command=='launch':p.add_argument('--credentials-env-file',type=Path,required=True)
    args=parser.parse_args()
    if args.command=='verify':
        verify(args.protocol,full_runtime=True);print(json.dumps({'verified':True,'fits_started':False}));return 0
    return globals()[args.command](args)


if __name__=='__main__':raise SystemExit(main())
