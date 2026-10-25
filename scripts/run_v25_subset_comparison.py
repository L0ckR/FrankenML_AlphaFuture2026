#!/usr/bin/env python3
"""Two live LLM release arms, four fixed tasks, one all-eight outer barrier.

freeze registers shared design and the exact v24 baseline. bind-candidate adds
one reviewed v25 archive before any candidate attempt. Baseline training may
start earlier; no outer scores are available until both phases complete.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import shutil
import stat
import struct
import subprocess
import sys
import time
import urllib.parse
import zipfile

ROOT = Path(__file__).resolve().parents[1]
EXPERIMENT = ROOT / 'experiments/v25_subset_20261022'
BASELINE_SHA = '95998dc258f791a9be2f985f86fc28aa3e61fbb80bdd119dca14058da5b8c447'
BASELINE_FREEZE = EXPERIMENT / 'baseline_freeze.json'
QUICK = ROOT / 'scripts/run_v22_llm_selection.py'
QUICK_SHA = 'b1bd75ee5e5d352e2dbefcb79b4154e07b5b63f49cfe2a8a289731a1f34cf2f0'
ORIGINALS = ('original_regression', 'original_classification_shift')
FRESH = ('protein_rmsd', 'trec_question_text')
CASES = ORIGINALS + FRESH
ARMS = ('baseline_v24', 'subset_v25')
MODEL = 'mimo-v2.6-flash'
PURPOSE = 'integrated_v25_screening_and_qwen_reference_context_vs_exact_v24_live_llm'
SETTINGS = {'seconds': 3600, 'threads': 8, 'memory_mb': 24576, 'seed': 20261028,
    'policy': 'portfolio', 'budget_mode': 'time', 'execution': 'async', 'refit': True,
    'trial_seconds': 720,
    'trials': 10000, 'secondary_fits': 40000, 'llm_max_calls': 1000, 'llm_max_tokens': 16000000}
ARM_CONTEXT = {
    'baseline_v24': {'kind': 'legacy_payload_character_cap',
        'environment': {'FRANKEN_LLM_CONTEXT_CHARS': '18000'},
        'unset_environment': ['FRANKEN_LLM_CONTEXT_TOKENS', 'FRANKEN_LLM_REPLY_RESERVE_TOKENS'],
        'payload_character_cap': 18000, 'window_tokens': None, 'reply_reserve_tokens': None,
        'tokenizer_reference': None, 'provider_native_token_count_verified': False},
    'subset_v25': {'kind': 'qwen_reference_token_admission',
        'environment': {'FRANKEN_LLM_CONTEXT_TOKENS': '65536', 'FRANKEN_LLM_REPLY_RESERVE_TOKENS': '8192'},
        'unset_environment': ['FRANKEN_LLM_CONTEXT_CHARS'],
        'payload_character_cap': None, 'window_tokens': 65536, 'reply_reserve_tokens': 8192,
        'template_overhead_reserved_tokens': 1024, 'tokenizer_reference': 'Qwen/Qwen3.8-27B',
        'provider_native_token_count_verified': False},
}
UNSET_CAPS = ('FRANKEN_MAX_TRIALS', 'FRANKEN_MAX_SECONDARY_FITS',
              'FRANKEN_LLM_MAX_CALLS', 'FRANKEN_LLM_MAX_TOKENS')
CPU_POOLS = (tuple(range(8)), tuple(range(8, 16)))
LIMITATIONS = [
    'One seed and one outer split per task. No global SOTA, statistical significance or Boosters score is established; raw metrics are not averaged.',
    'The two original outer partitions were exposed before this experiment and are diagnostic. The two new tasks are separately preregistered before fits; their external targets remain unavailable until all eight attempts complete.',
    'Both reviewed releases are available before the intended all-phase launch. The four waves interleave and counterbalance release order across task pairs while retaining each task CPU pool. The shared plan and append-only candidate binding precede fits; provider changes and task interactions can still confound results.',
    'Each attempt has one shared 3600-second ceiling including startup, imports, preprocessing, API, model fitting, refit and prediction. Time-mode emergency guards remain, and no artificial wait or automatic retry is used.',
    'Both arms use the same cheap Go MiMo route, generated features, async execution, portfolio policy, seed and common inner partitions. No offline arm or model/provider fallback is included.',
    'This compares integrated release changes: v24 retains its 18000-character payload cap; v25 combines hypothesis screening with a 65536-token Qwen3.8-reference context window, including an 8192-token response reservation. A gain cannot be attributed to subset screening alone.',
    'Qwen/Qwen3.8-27B is the offline reference tokenizer, not the model serving requests. MiMo remains the provider model; its native tokenizer and hosting chat template are not independently counted. The response reservation is client accounting, not a server output cap, and the separate 16000000-output-token emergency spending guard remains unchanged.',
    'Two simultaneous attempts use separate sets of four physical cores with two SMT threads per core, each with a 24576-MiB sampled aggregate RSS ceiling. This local 24-GiB comparison differs from the 32-GiB competition default. Shared-host scheduling and provider latency can affect utilization.',
    'The previously sealed Python/source/native/distribution runtime is reused and its scope recorded; both new release archives are separately hashed. Existing excluded bytecode caches are not fully sealed.',
    'Technical pass, successful provider responses, novel full-development LLM trials, subset-only fits, promoted hypotheses and selected code/ancestry are separate outcomes. Subset fits are not full-development training or external quality evidence.',
    'Selected ancestry and inner ablations demonstrate execution and selection, not causal external quality improvement. No quality gain or positive selected LLM weight is required for technical pass.',
    'All eight receipts, including failed attempts, precede a single external evaluation. An interrupted attempt without a receipt is never silently retried. Failed attempts remain visible and cannot establish a quality win.',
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
    return quick, base


def dependencies(quick, base):
    values = quick.dependencies(base)
    for path in (Path(__file__).resolve(), ROOT / 'tests/test_v25_subset_comparison.py', BASELINE_FREEZE,
                 ROOT / 'scripts/prepare_v25_constructor.py', ROOT / 'scripts/prepare_v25_contracts.py',
                 ROOT / 'scripts/prepare_v21_comparison_inputs.py', EXPERIMENT / 'prepare_originals.py',
                 ROOT / 'scripts/prepare_v25_holdout.py', ROOT / 'tests/test_prepare_v25_holdout.py',
                 ROOT / 'official/requirements.txt',
                 EXPERIMENT / 'data/source_selection.json', EXPERIMENT / 'data/download_receipt.json',
                 EXPERIMENT / 'data/preparation_started.json'):
        values[str(path.resolve())] = sha(path)
    return values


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


def schedule():
    return [{'arm': ARMS[(wave + index) % 2], 'case': pair[index], 'batch': group * 2 + wave,
             'seed': SETTINGS['seed'], 'cpus': list(CPU_POOLS[index])}
            for group, pair in enumerate((ORIGINALS, FRESH)) for wave in range(2) for index in range(2)]


def manifest_cases(path, base):
    manifest = read(path)
    entries = manifest.get('cases')
    require(isinstance(entries, dict) and set(entries) == set(CASES), 'Exactly the four preregistered cases are required')
    result = {}
    for name in CASES:
        entry = entries[name]
        directory = Path(entry['case_directory']).resolve()
        meta = entry['metadata']
        public = read(directory / 'metadata.json')
        require(directory.name == name and meta.get('name') == public.get('name') == name,
                'Case name/path mismatch: ' + name)
        require(all(meta.get(key) == public.get(key) for key in ('task_type', 'metric', 'target', 'id_columns')),
                'Public/canonical task identity differs: ' + name)
        base.scoring.validate_metadata(meta)
        expected_type = 'classification' if name in (ORIGINALS[1], FRESH[1]) else 'regression'
        require(meta['task_type'] == expected_type and meta['metric'] == ('macro_f1' if expected_type == 'classification' else 'rmse'),
                'Wrong preregistered task type or metric: ' + name)
        inputs = {rel: sha(directory / rel) for rel in base.automl.INPUT_FILES}
        require(inputs == entry['input_sha256'], 'Input bytes differ from preparation seal: ' + name)
        exposed = meta.get('audit_labels_previously_revealed') is True or meta.get('split', {}).get('audit_labels_previously_revealed') is True
        require(exposed == (name in ORIGINALS), 'Incorrect fresh/exposed case declaration: ' + name)
        labels = Path(entry['evaluator_path']).resolve()
        require(not labels.is_relative_to(directory) and sha(labels) == entry['evaluator_sha256'],
                'Evaluator separation/hash failed: ' + name)
        shared = entry['common_split']
        require(sha(shared['path']) == shared['sha256'], 'Common split changed: ' + name)
        split = read(shared['path'])
        require(shared['source_archive_sha256'] == BASELINE_SHA
                and split['seed'] == SETTINGS['seed']
                and split['source_train_sha256'] == inputs['data/train.csv'], 'Split source/seed mismatch: ' + name)
        all_indices = []
        partitions = []
        for key in ('train_indices', 'valid_indices', 'confirmation_indices', 'excluded_indices'):
            values = split[key]
            require(isinstance(values, list) and all(type(i) is int and i >= 0 for i in values), 'Invalid split positions')
            all_indices.extend(values)
            if key != 'excluded_indices':
                partitions.append(struct.pack('<' + str(len(values)) + 'q', *values))
        require(split['train_indices'] and split['valid_indices'] and len(all_indices) == len(set(all_indices))
                and set(all_indices) == set(range(len(all_indices))), 'Split overlaps or loses training rows')
        require(hashlib.sha256(b''.join(partitions)).hexdigest() == shared['engine_split_hash'], 'Split hash differs from positions')
        contract = entry.get('input_contract')
        require(isinstance(contract, dict), 'Canonical input contract is required')
        if contract:
            require(sha(contract['path']) == contract['sha256'], 'Input contract changed')
            raw = read(contract['path'])
            require(raw.get('source_archive_sha256') == BASELINE_SHA and raw.get('source_input_sha256') == inputs
                    and raw.get('split_sha256') == shared['sha256'] and raw.get('models_fitted') == 0
                    and raw.get('provider_calls') == 0 and raw.get('outer_labels_read') is False,
                    'Canonical loader contract provenance failed')
            require(all(meta.get(k) == v for k, v in raw.get('canonical_metadata', {}).items()), 'Canonical metadata changed')
            require(raw.get('preparer_sha256') == sha(ROOT / 'scripts/prepare_v25_constructor.py'),
                    'Canonical constructor implementation changed')
            bundle = raw.get('matrix_bundle', {})
            require(sha(bundle['path']) == bundle['sha256'], 'Canonical matrix bundle changed')
        result[name] = {'path': str(directory), 'metadata': meta, 'input_sha256': inputs,
            'evaluator_path': str(labels), 'evaluator_sha256': entry['evaluator_sha256'],
            'common_split': shared, 'input_contract': contract, 'diagnostic_original': name in ORIGINALS}
    return result


def freeze(args):
    quick, base = helpers()
    require(not args.output.exists(), 'Use a new protocol output directory')
    baseline = read(BASELINE_FREEZE)['archive']
    require(sha(baseline['path']) == baseline['sha256'] == BASELINE_SHA, 'Exact v24 baseline changed')
    files = archive_files(baseline['path'])
    require({n: hashlib.sha256(b).hexdigest() for n, b in files.items()} == read(BASELINE_FREEZE)['source_files'],
            'Baseline source inventory changed')
    # Freeze the exact launcher source; ambient provider settings may belong to
    # another experiment. Only this public identity is persisted, never the key.
    provider = public_provider_identity(credential_environment(args.credentials_env_file))
    base.verify_runtime(args.runtime_seal)
    sealed = read(args.runtime_seal)
    require(Path(sealed['base_venv']).resolve() == Path(sys.prefix).resolve(), 'Runtime seal uses another Python environment')
    plan = {'schema_version': 1, 'purpose': PURPOSE, 'created_utc': base.legacy.utc(),
        'settings': SETTINGS, 'arm_context': ARM_CONTEXT,
        'unset_environment_caps': list(UNSET_CAPS), 'cases': manifest_cases(args.manifest, base),
        'schedule': schedule(), 'attempt_count': 8, 'concurrency': 2, 'cpu_pools': [list(p) for p in CPU_POOLS],
        'baseline_archive': baseline, 'candidate_binding': str((args.output / 'candidate_binding.json').resolve()),
        'provider': provider, 'provider_identity_source': 'validated_credentials_envmap_public_fields_only',
        'runtime_seal': {'path': str(args.runtime_seal.resolve()), 'sha256': sha(args.runtime_seal)},
        'runtime_seal_original_archive': sealed.get('source_archive'),
        'manifest': str(args.manifest.resolve()), 'manifest_sha256': sha(args.manifest),
        'python_executable': str(Path(sys.executable).absolute()), 'python_binary_sha256': sha(sys.executable),
        'dependency_sha256': dependencies(quick, base), 'host_at_freeze': resource_preflight(),
        'no_retry': True, 'model_fallback': False, 'credentials_saved': False,
        'quality_gain_required': False, 'selected_llm_weight_required': False,
        'candidate_freeze_policy': 'Single append-only binding before candidate fits; no outer evaluation until all eight receipts',
        'limitations': LIMITATIONS}
    args.output.mkdir(parents=True)
    base.write_new(args.output / 'comparison_plan.json', plan)
    print(json.dumps({'protocol': str(args.output / 'comparison_plan.json'), 'sha256': sha(args.output / 'comparison_plan.json'),
                      'fits_started': False, 'candidate_archive_pending': True}))
    return 0


def verify(path, *, require_candidate=False, full_runtime=False):
    plan = read(path)
    quick, base = helpers()
    expected = {'schema_version': 1, 'purpose': PURPOSE, 'settings': SETTINGS, 'arm_context': ARM_CONTEXT,
        'unset_environment_caps': list(UNSET_CAPS), 'schedule': schedule(), 'attempt_count': 8,
        'concurrency': 2, 'cpu_pools': [list(p) for p in CPU_POOLS], 'no_retry': True,
        'model_fallback': False, 'credentials_saved': False, 'quality_gain_required': False,
        'selected_llm_weight_required': False, 'limitations': LIMITATIONS,
        'provider_identity_source': 'validated_credentials_envmap_public_fields_only'}
    require(all(plan.get(k) == v for k, v in expected.items()), 'Frozen shared design changed')
    require(plan['dependency_sha256'] == dependencies(quick, base), 'Executor dependency changed')
    require(sha(plan['manifest']) == plan['manifest_sha256'] and manifest_cases(plan['manifest'], base) == plan['cases'],
            'Data, loader contract or split changed')
    require(sha(sys.executable) == plan['python_binary_sha256'], 'Python binary changed')
    require(plan['baseline_archive'] == read(BASELINE_FREEZE)['archive']
            and sha(plan['baseline_archive']['path']) == BASELINE_SHA, 'Baseline release changed')
    require(plan['provider']['model'] == MODEL and plan['provider']['provider_headers'] == 'opencode_go', 'Provider route changed')
    require(sha(plan['runtime_seal']['path']) == plan['runtime_seal']['sha256'], 'Runtime manifest changed')
    if full_runtime:
        base.verify_runtime(plan['runtime_seal']['path'])
    binding_path = Path(plan['candidate_binding'])
    require(binding_path == Path(path).resolve().parent / 'candidate_binding.json', 'Candidate binding points outside protocol')
    if require_candidate or binding_path.exists():
        binding = read(binding_path)
        require(binding['plan_sha256'] == sha(path) and binding['outer_labels_read'] is False,
                'Candidate binding does not match shared plan')
        require(sha(binding['archive']['path']) == binding['archive']['sha256'] != BASELINE_SHA, 'Candidate archive changed or equals baseline')
        files = archive_files(binding['archive']['path'])
        require({n: hashlib.sha256(b).hexdigest() for n, b in files.items()} == binding['source_files'], 'Candidate inventory changed')
    return plan, base


def bind_candidate(args):
    plan, base = verify(args.protocol)
    root = args.protocol.resolve().parent
    require(not (root / 'runs/subset_v25').exists() and not (root / 'evaluation_started.json').exists(),
            'Candidate must be frozen before its first attempt and external evaluation')
    require(sha(args.archive) == args.archive_sha256 != BASELINE_SHA, 'Candidate SHA mismatch or unchanged baseline')
    files = archive_files(args.archive)
    base.write_new(plan['candidate_binding'], {'schema_version': 1, 'created_utc': base.legacy.utc(),
        'plan_sha256': sha(args.protocol), 'archive': {'path': str(args.archive.resolve()), 'sha256': args.archive_sha256},
        'source_files': {n: hashlib.sha256(b).hexdigest() for n, b in files.items()}, 'outer_labels_read': False,
        'baseline_completed_receipts': sorted(str(p.relative_to(root)) for p in (root / 'runs/baseline_v24').glob('*/harness_receipt.json'))})
    print(json.dumps({'bound': plan['candidate_binding'], 'candidate_sha256': args.archive_sha256, 'fits_started': False}))
    return 0


def selected_archive(plan, arm):
    return plan['baseline_archive'] if arm == ARMS[0] else read(plan['candidate_binding'])['archive']


def environment(plan, directory, arm):
    require(arm in ARM_CONTEXT and plan.get('arm_context', {}).get(arm) == ARM_CONTEXT[arm],
            'Attempt context policy differs from the frozen release arm')
    allowed = {'PATH', 'HOME', 'LANG', 'LC_ALL', 'LD_LIBRARY_PATH', 'TMPDIR'}
    env = {key: value for key, value in os.environ.items() if key in allowed}
    env.update({key: os.environ[key] for key in ('OPENAI_API_KEY', 'OPENAI_MODEL', 'OPENAI_BASE_URL')})
    env.update(FRANKEN_SECONDS='3600', FRANKEN_THREADS='8', FRANKEN_MEMORY_MB='24576',
        FRANKEN_SEED=str(SETTINGS['seed']), FRANKEN_POLICY='portfolio', FRANKEN_BUDGET_MODE='time',
        FRANKEN_LLM_EXECUTION='async', FRANKEN_LLM='1', FRANKEN_LLM_LOOP='adaptive',
        FRANKEN_LLM_FEATURES='1', FRANKEN_LLM_TOOLKIT='1', FRANKEN_LLM_API_FORMAT='chat_completions',
        FRANKEN_LLM_PROVIDER_HEADERS=plan['provider']['provider_headers'], FRANKEN_LLM_THINKING='default',
        FRANKEN_REFIT='1', FRANKEN_TRIAL_SECONDS='720',
        PYTHONHASHSEED=str(SETTINGS['seed']), PYTHONNOUSERSITE='1', PYTHONDONTWRITEBYTECODE='1',
        PYTHONPYCACHEPREFIX=str(directory / 'empty_pycache'), CUDA_VISIBLE_DEVICES='',
        OMP_NUM_THREADS='8', OPENBLAS_NUM_THREADS='8', MKL_NUM_THREADS='8', NUMEXPR_NUM_THREADS='8',
        HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', MPLCONFIGDIR=str(directory / 'mpl_cache'))
    env.update(plan['arm_context'][arm]['environment'])
    require(not set(plan['arm_context'][arm]['unset_environment']) & env.keys(),
            'An incompatible context override leaked across release arms')
    require(not set(UNSET_CAPS) & env.keys(), 'Explicit count caps leaked into time-mode environment')
    return env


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


def context_audit(arm, environment_record, usage, events):
    """Audit saved admission measurements without reading raw prompt content."""
    policy = ARM_CONTEXT[arm]
    errors = []
    def check(condition, reason, **fields):
        if not condition:
            errors.append({'reason': reason, **fields})
    def integer(value):
        return type(value) is int and value >= 0
    check(all(environment_record.get(k) == v for k, v in policy['environment'].items())
          and not set(policy['unset_environment']) & environment_record.keys(), 'exact_release_context_environment')
    requests = [r for r in events if r.get('event') == 'request']
    configuration = [r for r in events if r.get('event') == 'configuration']
    recorded_budget = usage.get('context_budget')
    methods = {}
    totals, input_counts = [], []
    if arm == 'baseline_v24':
        check(recorded_budget is None and all(r.get('context_budget') is None for r in configuration + requests),
              'exact_v24_legacy_context_accounting')
    else:
        expected_summary = {'window_tokens': policy['window_tokens'],
            'reply_reserve_tokens': policy['reply_reserve_tokens'],
            'template_overhead_reserved_tokens': policy['template_overhead_reserved_tokens'],
            'explicit_payload_char_cap': None, 'tokenizer_reference': policy['tokenizer_reference'],
            'runtime_downloads': False, 'server_output_limit_set': False}
        for row in [usage, *configuration]:
            budget = row.get('context_budget') or {}
            check(all(k in budget and typed_same(budget[k], v) for k, v in expected_summary.items()),
                  'qwen_reference_context_configuration')
        for request in requests:
            budget = request.get('context_budget') or {}
            call = request.get('call')
            keys = ('system_tokens', 'content_tokens', 'input_tokens', 'total_budgeted_tokens',
                    'template_overhead_reserved_tokens', 'reserved_response_tokens', 'packing_slack_tokens')
            numeric = all(integer(budget.get(k)) for k in keys)
            check(numeric, 'request_token_counts_are_nonnegative_integers', call=call)
            check(budget.get('fits') is True and budget.get('window_tokens') == policy['window_tokens']
                  and budget.get('reserved_response_tokens') == policy['reply_reserve_tokens']
                  and budget.get('template_overhead_reserved_tokens') == policy['template_overhead_reserved_tokens']
                  and budget.get('packing_slack_tokens') == 0 and budget.get('explicit_payload_char_cap') is None
                  and budget.get('server_template_exact') is False and budget.get('server_output_limit_set') is False,
                  'request_uses_declared_reference_admission', call=call)
            if numeric:
                check(budget['input_tokens'] == budget['system_tokens'] + budget['content_tokens']
                      + budget['template_overhead_reserved_tokens']
                      and budget['total_budgeted_tokens'] == budget['input_tokens'] + budget['reserved_response_tokens']
                      + budget['packing_slack_tokens'] and budget['total_budgeted_tokens'] <= policy['window_tokens'],
                      'full_message_and_reply_reservation_fit_token_window', call=call)
                totals.append(budget['total_budgeted_tokens'])
                input_counts.append(budget['input_tokens'])
            method = budget.get('token_count_method')
            check((method == 'qwen3.8_reference_bpe' and budget.get('text_token_count_exact_for_reference') is True)
                  or (method == 'qwen3.8_reference_with_utf8_upper_bound'
                      and budget.get('text_token_count_exact_for_reference') is False),
                  'declared_qwen_reference_count_method', call=call)
            methods[str(method)] = methods.get(str(method), 0) + 1
    characters = [r['input_characters'] for r in requests if integer(r.get('input_characters'))]
    return {'passed': not errors, 'errors': errors, 'policy': policy,
        'provider_model': MODEL, 'provider_native_token_count_verified': False,
        'request_count': len(requests), 'reference_token_count_methods': methods,
        'max_observed_input_characters': max(characters, default=None),
        'max_observed_reference_input_tokens': max(input_counts, default=None),
        'max_observed_reference_total_with_reply_tokens': max(totals, default=None),
        'context_rejections': sum(r.get('event') == 'context_budget_rejected' for r in events),
        'configured_budget': recorded_budget,
        'scope': 'Saved admission counters, typed configuration and sealed source; raw prompts are not independently retokenized and MiMo native tokenizer/template are not verified.'}


def agent_evidence(directory, job, plan, base):
    projected = copy.deepcopy(plan)
    projected['archives'] = {'current': selected_archive(plan, job['arm'])}
    proxy = {**job, 'arm': 'optuna_llm'}
    audit = base.agent_evidence(directory, proxy, projected)
    audit['checks'].pop('optuna_enabled', None)
    report, usage = audit['report'], audit['activity']['llm_usage']
    work = base.safe_work(report, directory / 'task')
    config = base.optional_json(work / 'config.json', {})
    events = base.legacy.jsonl(work / 'llm_events.jsonl')
    context = context_audit(job['arm'], read(directory / 'environment.json'), usage, events)
    audit['context_audit'] = context
    audit['checks']['release_context_policy'] = context['passed']
    screen = screening_audit(work, report, base.optional_json(work / 'trials.json', []),
        events, base.optional_json(work / 'research_results.json', []),
        read(plan['cases'][job['case']]['common_split']['path']), plan['cases'][job['case']]['metadata']['metric'],
        expected=job['arm'] == ARMS[1])
    audit['screening_audit'] = screen
    audit['research_audit'] = integrate_screening_research_audit(audit['research_audit'], screen)
    audit['checks']['research_evidence_integrity'] = audit['research_audit']['passed']
    audit['checks']['subset_screening_integrity'] = screen['passed']
    audit['checks'].update(portfolio_policy=report.get('policy') == 'portfolio',
        time_budget_mode=config.get('budget_mode') == 'time' and usage.get('budget_mode') == 'time',
        asynchronous_execution=config.get('llm_execution') == 'async',
        emergency_api_guards=usage.get('api_limit_source') == 'emergency' and usage.get('output_limit_source') == 'emergency',
        emergency_fit_guards=config.get('primary_limit_source') == 'emergency' and config.get('secondary_limit_source') == 'emergency')
    llm = audit['llm_audit']
    trained, novel = llm.get('trained_llm_trials', 0), llm.get('novel_relative_to_observed_builtin_trials', 0)
    audit['activity'].update(trained_llm_trials=trained, trained_novel_llm_trials=novel,
        generated_feature_trained_trials=llm.get('generated_feature_trained_trials', 0),
        changed_generated_feature_trained_trials=llm.get('changed_generated_feature_trained_trials', 0),
        trained_llm_treatment_received=llm.get('provider_success_observed') is True and trained > 0 and novel > 0,
        budget_mode=config.get('budget_mode'), budget_control=report.get('time_budget'),
        context_admission=context,
        screening_summary=report.get('screening_summary', report.get('screening')),
        full_primary_training_scope='Only primary trials in trials.json; isolated screening fits reported separately')
    return audit


def run(args):
    import fcntl
    require(args.arm in ARMS and args.case in CASES, 'Attempt outside declared design')
    root = args.protocol.resolve().parent
    with (root / f'.cpu_pool_{CASES.index(args.case) % 2}.lock').open('a') as lease:
        fcntl.flock(lease.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        plan, base = verify(args.protocol, require_candidate=args.arm == ARMS[1])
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


def process_identity(pid):
    try:
        fields = Path(f'/proc/{pid}/stat').read_text().rsplit(')', 1)[1].split()
        return None if fields[0] == 'Z' else {'pid': int(pid), 'start_ticks': fields[19]}
    except (FileNotFoundError, ProcessLookupError):
        return None


def active_process(record):
    identity = record.get('process')
    return identity is not None and process_identity(identity['pid']) == identity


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
        plan, base = verify(args.protocol, require_candidate=args.phase != 'baseline', full_runtime=True)
        require(base.legacy.provider_identity(require_key=True) == plan['provider'],
                'Suite provider differs from the frozen credential envmap; no attempts started')
        phase_arms = ARMS if args.phase == 'all' else (ARMS[0] if args.phase == 'baseline' else ARMS[1],)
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


def launch(args):
    import fcntl
    root = args.protocol.resolve().parent
    plan, base = verify(args.protocol, require_candidate=args.phase != 'baseline')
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
                          'automatic_evaluation_after_all_eight': args.phase != 'baseline'}))
    return 0


def compare(current, baseline, metric, require_treatment=False):
    if not all(row['passed'] for row in (current, baseline)):
        return {'available': False, 'outcome': 'unavailable_failed_attempt', 'quality_gain': None}
    if require_treatment and not all((row.get('activity') or {}).get('trained_llm_treatment_received') is True
                                    for row in (current, baseline)):
        return {'available': False, 'outcome': 'unavailable_without_both_arms_full_llm_training', 'quality_gain': None}
    gain = (-1 if metric == 'rmse' else 1) * (current['outer_metrics'][metric] - baseline['outer_metrics'][metric])
    return {'available': True, 'quality_gain': gain, 'outcome': 'win' if gain > 0 else 'loss' if gain < 0 else 'tie'}


def evaluate(args):
    plan, base = verify(args.protocol, require_candidate=True, full_runtime=True)
    outcomes = completed(args.protocol, plan, base)
    root = args.protocol.resolve().parent
    base.write_new(root / 'evaluation_started.json', {'plan_sha256': sha(args.protocol),
        'candidate_binding_sha256': sha(plan['candidate_binding']), 'started_utc': base.legacy.utc(),
        'all_eight_attempts_completed_before_labels': True,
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
            if receipt['passed'] and outer_error is None:
                try:
                    pred, test, _, columns = base.scoring.prediction_frame(receipt['prediction_path'], case)
                    require(np.array_equal(test[meta['id_columns'][0]].astype(str).to_numpy(), ids), 'External evaluator IDs differ')
                    result['outer_metrics'] = base.scoring.metric_values(meta, truth, pred[columns].to_numpy(), train, test)
                    require(all(math.isfinite(value) for value in result['outer_metrics'].values()), 'Nonfinite external metric')
                except Exception as exc:
                    result['error'] = base.safe_error(exc)
            result['passed'] = receipt['passed'] and result['error'] is None and meta['metric'] in result['outer_metrics']
            row['arms'][arm] = result
        baseline, current = (row['arms'][arm] for arm in ARMS)
        row['assigned_live_comparison'] = compare(current, baseline, meta['metric'])
        row['both_arms_full_llm_training_comparison'] = compare(current, baseline, meta['metric'], True)
        rows.append(row)
    output = {'schema_version': 1, 'purpose': PURPOSE, 'plan_sha256': sha(args.protocol),
        'candidate_binding_sha256': sha(plan['candidate_binding']), 'attempt_count': 8,
        'all_eight_attempts_completed_before_labels': True, 'cases': rows, 'settings': SETTINGS,
        'arm_context': ARM_CONTEXT,
        'passed_attempts': sum(r['passed'] for row in rows for r in row['arms'].values()),
        'limitations': LIMITATIONS, 'quality_gain_required': False}
    base.write_new(root / 'comparison.json', output)
    print(json.dumps({'comparison': str(root / 'comparison.json'), 'passed_attempts': output['passed_attempts']}))
    return 0 if output['passed_attempts'] == 8 else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    p = sub.add_parser('freeze')
    p.add_argument('--manifest', type=Path, required=True)
    p.add_argument('--runtime-seal', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--credentials-env-file', type=Path, required=True)
    for command in ('verify', 'bind-candidate', 'run', 'suite', 'launch', 'evaluate'):
        p = sub.add_parser(command)
        p.add_argument('--protocol', type=Path, required=True)
        if command == 'bind-candidate':
            p.add_argument('--archive', type=Path, required=True)
            p.add_argument('--archive-sha256', required=True)
        if command == 'run':
            p.add_argument('--arm', choices=ARMS, required=True)
            p.add_argument('--case', choices=CASES, required=True)
        if command in ('suite', 'launch'):
            p.add_argument('--phase', choices=('baseline', 'candidate', 'all'), required=True)
            p.add_argument('--resume', action='store_true')
        if command == 'launch':
            p.add_argument('--credentials-env-file', type=Path, required=True)
    args = parser.parse_args()
    if args.command == 'verify':
        verify(args.protocol, full_runtime=True)
        print(json.dumps({'verified': True, 'fits_started': False}))
        return 0
    return globals()[args.command.replace('-', '_')](args)


if __name__ == '__main__':
    raise SystemExit(main())
