#!/usr/bin/env python3
"""Sealed V22+MiniMax versus V21+MiniMax; four 177-minute ceilings.

Freeze and verify do not fit, call a provider, or deserialize external targets.
Launch detaches a resumable coordinator; only completed attempts may be scored.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
QUICK = ROOT / 'scripts/run_v22_llm_selection.py'
QUICK_SHA = 'b1bd75ee5e5d352e2dbefcb79b4154e07b5b63f49cfe2a8a289731a1f34cf2f0'
QUICK_PLAN = ROOT / 'experiments/v22_llm_selection_20261022/quick/comparison_plan.json'
QUICK_PLAN_SHA = '0a16004765aa2b456aede9283c178bd87fe26d6fe3c16d55f15a17998ddfc1b4'
QUICK_COMPARISON_SHA = '2b6a8438751efa63a76586c8c2d0ad547f010c96d038411a3d2072fbf0b01c68'
CURRENT_SHA = 'ea042b34314b010f1a8d7f8241155468fb9ecf8fee90a885c578c7e4500b235a'
PREVIOUS_SHA = 'b7928c6cb0f0a932176ef73a97a6fa685876be9fe2824df7f2102d9ec25f5a10'
CASES = ('original_classification_shift', 'waveform_v1')
ARMS = ('current_llm', 'previous_v21_llm')
SETTINGS = {'seconds': 10620, 'trials': 72, 'threads': 8, 'memory_mb': 32768,
            'seed': 20261028, 'llm_max_calls': 12, 'llm_max_tokens': 64000,
            'llm_context_chars': 18000, 'secondary_fits': 8, 'policy': 'portfolio'}
PURPOSE = 'v22_vs_v21_minimax_full_budget_exposed_classification_diagnostics'
LIMITATIONS = [
    'Both original classification and Waveform outer splits were exposed in the sealed quick comparison. This is a diagnostic followup, not a fresh holdout or SOTA benchmark.',
    'Both arms enable the same MiniMax free route and generated features. There is no offline arm or automatic model/provider fallback.',
    '10620 seconds (2h57m) is a per-attempt ceiling including startup, imports, API time, search, refits and prediction. The submit-default portfolio and 72 primary trials are retained; the agent may stop early. No artificial waiting or automatic retry is used.',
    'One seed, two datasets and one outer split per dataset cannot establish robust superiority. LLM responses are stochastic and provider availability can differ between attempts.',
    'Two simultaneous jobs use disjoint eight-CPU pools. Each process tree has a 32768 MiB sampled RSS ceiling; two dedicated 32-GiB reservations are not provided on the roughly 60824-MiB shared host.',
    'The sealed V21 source/native/distribution runtime is reused; both release archives and executor dependencies are separately hashed. Excluded bytecode is not fully sealed.',
    'Technical pass, successful responses, novel LLM candidates actually trained, generated-code execution and selected lineage/code weight are separate outcomes. Both arms must have successful novel LLM training for a treated comparison; zero final LLM weight is legitimate.',
    'Selected ancestry and same-recipe inner ablations are evidence of execution and selection, not proof of causal outer improvement. Whole-mode differences include API delays, search ordering and early stopping.',
    'All four final attempts, including failures, must complete before the single external evaluation. An interrupted attempt without its receipt is not silently retried or counted as passed.',
]


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024**2), b''):
            h.update(block)
    return h.hexdigest()


def require(value, message):
    if not value:
        raise ValueError(message)


def helpers():
    require(sha(QUICK) == QUICK_SHA, 'Frozen quick executor changed')
    require(sha(QUICK_PLAN) == QUICK_PLAN_SHA, 'Frozen quick protocol changed')
    spec = importlib.util.spec_from_file_location('_v22_full_quick', QUICK)
    quick = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(quick)
    # Change only this private module instance; no quick file is modified.
    quick.SETTINGS = dict(SETTINGS)
    base = quick.helpers()
    return quick, base


def dependencies(quick, base):
    values = quick.dependencies(base)
    for p in (Path(__file__).resolve(), ROOT / 'tests/test_v22_full_budget.py', QUICK_PLAN,
              QUICK_PLAN.parent / 'comparison.json', QUICK_PLAN.parent / 'waveform_exposure.json'):
        values[str(p.resolve())] = sha(p)
    return values


def schedule():
    return [{'arm': arm, 'case': case, 'batch': batch, 'seed': SETTINGS['seed'],
             'cpus': list(range(index * 8, (index + 1) * 8))}
            for batch, arm in enumerate(ARMS) for index, case in enumerate(CASES)]


def reference_cases(quick, base, manifest):
    comparison = QUICK_PLAN.parent / 'comparison.json'
    require(sha(comparison) == QUICK_COMPARISON_SHA, 'Prior exposure comparison changed')
    exposure = read(QUICK_PLAN.parent / 'waveform_exposure.json')
    require(exposure['comparison_sha256'] == QUICK_COMPARISON_SHA and exposure['outer_labels_read'] is True,
            'Waveform exposure must be explicitly recorded')
    old = read(QUICK_PLAN)
    prior = base.exposure_snapshot(manifest)
    cases = base.manifest_cases(manifest, PREVIOUS_SHA, prior)
    result = {name: cases[name] for name in CASES}
    for name, case in result.items():
        require(case == old['cases'][name], 'Canonical input or split differs from measured quick input: ' + name)
        case['long_comparison_scope'] = 'previously exposed diagnostic'
    return result


def freeze(args):
    quick, base = helpers()
    output = args.output.resolve()
    require(not output.exists(), 'Use a new output directory')
    old = read(QUICK_PLAN)
    require(old['archives']['current']['sha256'] == CURRENT_SHA and old['archives']['previous_v21']['sha256'] == PREVIOUS_SHA,
            'Release identity mismatch')
    for archive in old['archives'].values():
        require(sha(archive['path']) == archive['sha256'], 'Release bytes changed')
        quick.default_policy(archive['path'], base)
    provider = base.legacy.provider_identity(require_key=False)
    require(provider == old['provider'], 'Only the previously frozen MiniMax free route is allowed')
    base.verify_runtime(old['runtime_seal']['path'])
    base.runtime_identity(old['runtime_seal']['path'], old['archives']['previous_v21'], old['deps_path'])
    plan = {'schema_version': 1, 'purpose': PURPOSE, 'created_utc': base.legacy.utc(),
            'settings': SETTINGS, 'schedule': schedule(), 'attempt_count': 4, 'concurrency': 2,
            'cases': reference_cases(quick, base, Path(old['manifest'])), 'archives': old['archives'],
            'provider': provider, 'deps_path': old['deps_path'], 'runtime_seal': old['runtime_seal'],
            'manifest': old['manifest'], 'manifest_sha256': old['manifest_sha256'],
            'reference_input_archive_sha256': PREVIOUS_SHA,
            'python_binary_sha256': sha(sys.executable), 'python_executable': str(Path(sys.executable).absolute()),
            'dependency_sha256': dependencies(quick, base), 'host_at_freeze': quick.resource_preflight(),
            'previous_exposure_comparison_sha256': QUICK_COMPARISON_SHA,
            'quality_gain_required': False, 'selected_llm_weight_required': False,
            'treatment_gate': 'both_arms_successful_response_and_novel_llm_training',
            'no_retry': True, 'model_fallback': False, 'credentials_saved': False,
            'automatic_evaluation_after_all_attempts': True, 'limitations': LIMITATIONS}
    output.mkdir(parents=True)
    base.write_new(output / 'comparison_plan.json', plan)
    print(json.dumps({'protocol': str(output / 'comparison_plan.json'), 'sha256': sha(output / 'comparison_plan.json'),
                      'attempts': 4, 'fits_started': False}))
    return 0


def verify(path, full_runtime=True):
    plan = read(path)
    quick, base = helpers()
    expected = {'schema_version': 1, 'purpose': PURPOSE, 'settings': SETTINGS, 'schedule': schedule(),
                'attempt_count': 4, 'concurrency': 2, 'reference_input_archive_sha256': PREVIOUS_SHA,
                'quality_gain_required': False, 'selected_llm_weight_required': False,
                'treatment_gate': 'both_arms_successful_response_and_novel_llm_training',
                'no_retry': True, 'model_fallback': False, 'credentials_saved': False,
                'automatic_evaluation_after_all_attempts': True, 'limitations': LIMITATIONS,
                'previous_exposure_comparison_sha256': QUICK_COMPARISON_SHA}
    require(all(plan.get(k) == v for k, v in expected.items()), 'Frozen design changed')
    require(plan['dependency_sha256'] == dependencies(quick, base), 'Executor dependencies changed')
    require(sha(plan['manifest']) == plan['manifest_sha256'], 'Manifest changed')
    require(sha(sys.executable) == plan['python_binary_sha256'], 'Python changed')
    require(reference_cases(quick, base, Path(plan['manifest'])) == plan['cases'], 'Inputs/splits changed')
    original = read(QUICK_PLAN)
    for key in ('archives', 'provider', 'deps_path', 'runtime_seal'):
        require(plan[key] == original[key], 'Quick sealed identity differs: ' + key)
    for archive in plan['archives'].values():
        require(sha(archive['path']) == archive['sha256'], 'Archive changed')
        quick.default_policy(archive['path'], base)
    require(sha(plan['runtime_seal']['path']) == plan['runtime_seal']['sha256'], 'Runtime seal changed')
    if full_runtime:
        base.verify_runtime(plan['runtime_seal']['path'])
    base.runtime_identity(plan['runtime_seal']['path'], plan['archives']['previous_v21'], plan['deps_path'])
    return plan, quick, base


def run(args):
    import fcntl
    require(args.case in CASES and args.arm in ARMS, 'Attempt outside declared schedule')
    # Acquire before expensive verification, so resume can observe the lease.
    lease = args.protocol.resolve().parent / f'.cpu_pool_{CASES.index(args.case)}.lock'
    with lease.open('a') as stream:
        fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        plan, quick, base = verify(args.protocol)
        return quick.run_attempt(args, plan, base)


def process_identity(pid):
    try:
        # /proc comm may contain spaces or parentheses. Fields after final ')' start with state.
        fields = Path(f'/proc/{pid}/stat').read_text().rsplit(')', 1)[1].split()
        if fields[0] == 'Z':
            return None
        return {'pid': int(pid), 'start_ticks': fields[19]}
    except (FileNotFoundError, ProcessLookupError):
        return None


def active_process(record):
    return record.get('process') is not None and process_identity(record['process']['pid']) == record['process']


def job_paths(root, job, base):
    key = base.job_id(job)
    directory = root / 'runs' / key
    return directory, directory / 'harness_receipt.json', root / 'launch_records' / (key.replace('/', '__') + '.json')


def await_existing(directory, receipt, launch):
    if receipt.is_file():
        require(read(receipt).get('completed') is True, 'Incomplete final receipt')
        return True
    if launch.is_file():
        record = read(launch)
        while active_process(record):
            time.sleep(1)
        require(receipt.is_file() and read(receipt).get('completed') is True,
                'Interrupted attempt has no final receipt; do not retry: ' + str(directory))
        return True
    require(not directory.exists(), 'Unregistered partial attempt; do not retry: ' + str(directory))
    return False


def suite(args):
    import fcntl
    root = args.protocol.resolve().parent
    with (root / '.suite.lock').open('a') as lease:
        fcntl.flock(lease.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        plan, quick, base = verify(args.protocol)
        started = root / 'suite_started.json'
        if started.exists():
            require(args.resume, 'Suite already started; use --resume, which never retries a partial attempt')
            require(read(started)['plan_sha256'] == sha(args.protocol), 'Started protocol differs')
        else:
            base.write_new(started, {'plan_sha256': sha(args.protocol), 'started_utc': base.legacy.utc(), 'attempts': 4})
        (root / 'launch_records').mkdir(exist_ok=True)
        for batch in range(2):
            active = []
            jobs = [job for job in plan['schedule'] if job['batch'] == batch]
            pending = []
            for job in jobs:
                directory, receipt, launch = job_paths(root, job, base)
                if not await_existing(directory, receipt, launch):
                    pending.append(job)
            if pending:
                quick.resource_preflight()
            for job in pending:
                directory, receipt, launch = job_paths(root, job, base)
                # Exclusive launch intent prevents duplicate launch across a crash window.
                intent = launch.with_suffix('.intent.json')
                require(not intent.exists(), 'Unresolved launch intent; no automatic retry: ' + str(intent))
                base.write_new(intent, {'job': job, 'plan_sha256': sha(args.protocol), 'created_utc': base.legacy.utc()})
                command = [sys.executable, str(Path(__file__).resolve()), 'run', '--protocol', str(args.protocol.resolve()),
                           '--arm', job['arm'], '--case', job['case']]
                process = subprocess.Popen(command, cwd=ROOT, start_new_session=True, stdin=subprocess.DEVNULL)
                base.write_new(launch, {'job': job, 'process': process_identity(process.pid),
                                       'started_utc': base.legacy.utc(), 'plan_sha256': sha(args.protocol)})
                active.append((job, process))
            for job, process in active:
                code = process.wait()
                directory, receipt, launch = job_paths(root, job, base)
                require(receipt.is_file() and read(receipt).get('completed') is True,
                        f'Attempt exited {code} without receipt; no automatic retry: {base.job_id(job)}')
        base.completed(args.protocol, plan)
        complete = root / 'suite_completed.json'
        if not complete.exists():
            base.write_new(complete, {'all_four_attempts_completed': True, 'attempt_count': 4,
                                      'completed_utc': base.legacy.utc(), 'outer_labels_opened': False})
        if (root / 'comparison.json').exists():
            require(read(root / 'comparison.json')['plan_sha256'] == sha(args.protocol), 'Existing comparison differs')
            print(json.dumps({'already_completed': True, 'rescored': False}))
            return 0
        return evaluate(args)


def credential_environment(path):
    values = read(path)
    allowed = {'OPENAI_API_KEY', 'OPENAI_BASE_URL', 'OPENAI_MODEL', 'FRANKEN_LLM_PROVIDER_HEADERS'}
    require(isinstance(values, dict) and set(values) <= allowed and all(isinstance(v, str) for v in values.values()),
            'Credential file must contain only the supported string ENV map')
    require(bool(values.get('OPENAI_API_KEY')), 'Credential ENV map lacks API key')
    env = dict(os.environ)
    env.update(values)
    env['PYTHONDONTWRITEBYTECODE'] = '1'
    return env


def launch(args):
    import fcntl
    root = args.protocol.resolve().parent
    with (root / '.launch.lock').open('a') as lease:
        fcntl.flock(lease.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        plan, quick, base = verify(args.protocol)
        records = sorted(root.glob('detached_launch_*.json'))
        require(not any(active_process(read(p)) for p in records), 'A detached coordinator is already active')
        require(not (root / 'comparison.json').exists(), 'Comparison already completed')
        require(not (root / 'evaluation_started.json').exists(), 'An evaluation was already attempted; do not rescore')
        env = credential_environment(args.credentials_env_file)
        # Credentials stay in the detached process environment. The worker checks
        # exact provider identity before any request; neither record nor log stores it.
        command = [sys.executable, str(Path(__file__).resolve()), 'suite', '--protocol', str(args.protocol.resolve())]
        if args.resume:
            command.append('--resume')
        index = len(records)
        with (root / f'detached_{index:03d}.log').open('xb') as log:
            process = subprocess.Popen(command, cwd=ROOT, env=env, start_new_session=True,
                                       stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)
        base.write_new(root / f'detached_launch_{index:03d}.json', {
            'process': process_identity(process.pid), 'plan_sha256': sha(args.protocol),
            'started_utc': base.legacy.utc(), 'resume': bool(args.resume), 'credentials_saved': False})
        print(json.dumps({'detached': True, 'pid': process.pid, 'protocol': str(args.protocol.resolve()),
                          'automatic_evaluation': True, 'credentials_saved': False}))
    return 0


def compare(current, previous, *, require_treatment=False):
    if not current['passed'] or not previous['passed']:
        return {'available': False, 'outcome': 'unavailable_failed_attempt', 'quality_gain': None}
    treated = all((row.get('activity') or {}).get('trained_llm_treatment_received') is True for row in (current, previous))
    if require_treatment and not treated:
        return {'available': False, 'outcome': 'unavailable_without_both_arms_novel_llm_training', 'quality_gain': None}
    gain = current['outer_metrics']['macro_f1'] - previous['outer_metrics']['macro_f1']
    return {'available': True, 'quality_gain': gain, 'outcome': 'win' if gain > 0 else 'loss' if gain < 0 else 'tie'}


def evaluate(args):
    plan, quick, base = verify(args.protocol)
    outcomes = base.completed(args.protocol, plan)
    root = args.protocol.resolve().parent
    base.write_new(root / 'evaluation_started.json', {'plan_sha256': sha(args.protocol),
        'started_utc': base.legacy.utc(), 'all_four_attempts_completed_before_labels': True,
        'receipt_sha256': {key: value['receipt_sha256'] for key, value in outcomes.items()}})
    import numpy as np
    import pandas as pd
    cases = []
    for name in CASES:
        case = plan['cases'][name]
        meta = case['metadata']
        row = {'case': name, 'metric': 'macro_f1', 'scope': 'previously exposed diagnostic', 'arms': {}}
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
                      'failure': receipt['error'], 'failed_checks': [k for k, v in receipt['checks'].items() if not v],
                      'activity': evidence.get('activity'), 'split': evidence.get('split'),
                      'resource_usage': receipt['resource_usage'], 'receipt_sha256': saved['receipt_sha256'],
                      'prediction_sha256': receipt['prediction_sha256']}
            if receipt['passed'] and outer_error is None:
                try:
                    pred, test, _, columns = base.scoring.prediction_frame(receipt['prediction_path'], case)
                    require(np.array_equal(test[meta['id_columns'][0]].astype(str).to_numpy(), ids), 'Evaluator IDs differ')
                    result['outer_metrics'] = base.scoring.metric_values(meta, truth, pred[columns].to_numpy(), train, test)
                    require(all(math.isfinite(v) for v in result['outer_metrics'].values()), 'Nonfinite metric')
                except Exception as exc:
                    result['error'] = base.safe_error(exc)
            result['passed'] = receipt['passed'] and result['error'] is None and 'macro_f1' in result['outer_metrics']
            row['arms'][arm] = result
        current, previous = (row['arms'][arm] for arm in ARMS)
        row['assigned_live_comparison'] = compare(current, previous)
        row['both_arms_trained_llm_comparison'] = compare(current, previous, require_treatment=True)
        cases.append(row)
    output = {'schema_version': 1, 'purpose': PURPOSE, 'plan_sha256': sha(args.protocol), 'attempt_count': 4,
              'all_four_attempts_completed_before_labels': True, 'cases': cases, 'settings': SETTINGS,
              'passed_attempts': sum(r['passed'] for c in cases for r in c['arms'].values()),
              'limitations': LIMITATIONS, 'quality_gain_required': False}
    base.write_new(root / 'comparison.json', output)
    print(json.dumps({'comparison': str(root / 'comparison.json'), 'passed_attempts': output['passed_attempts']}))
    return 0 if output['passed_attempts'] == 4 else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    p = sub.add_parser('freeze')
    p.add_argument('--output', type=Path, required=True)
    for command in ('verify', 'run', 'suite', 'launch', 'evaluate'):
        p = sub.add_parser(command)
        p.add_argument('--protocol', type=Path, required=True)
        if command == 'run':
            p.add_argument('--arm', choices=ARMS, required=True)
            p.add_argument('--case', choices=CASES, required=True)
        if command in ('suite', 'launch'):
            p.add_argument('--resume', action='store_true')
        if command == 'launch':
            p.add_argument('--credentials-env-file', type=Path, required=True)
    args = parser.parse_args()
    if args.command == 'verify':
        verify(args.protocol)
        print(json.dumps({'verified': True, 'fits_started': False}))
        return 0
    return globals()[args.command](args)


if __name__ == '__main__':
    raise SystemExit(main())
