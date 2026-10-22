#!/usr/bin/env python3
"""Seal 28 same-source live/off attempts plus four previous-release controls.

Uses the immutable v16 executor. Public schedule, not its unused compatibility
slots, defines the 32-attempt barrier. No freeze/run path opens outer labels.
"""
from __future__ import annotations

import argparse
import copy
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import run_v16_transfer as executor
from run_v16_provider_followup import origin_receipt
import v20_benchmark_adapter as adapter

CASES = ('iranian_churn', 'parkinsons_motor', 'farm_ads_text', 'yeast_cluster',
         'shill_bidding_anomaly', 'sushi_preferences_rank', 'power_plant')
PREVIOUS_CASES = ('iranian_churn', 'parkinsons_motor', 'farm_ads_text', 'power_plant')
SEEDS = (20261026, 20261027)
MODES = ('offline', 'adaptive')
MODEL = 'minimax-m3.1-flash-free'
PURPOSE = 'v20_same_source_llm_vs_off_two_seeds_and_previous_controls'
SETTINGS = dict(seconds=10620, trials=72, threads=8, memory_mb=26000,
    llm_max_calls=12, llm_max_tokens=64000, llm_context_chars=18000,
    policy='portfolio', llm_loop='adaptive', llm_features=True)
SECONDARY_FITS = 8
PREVIOUS_SHA256 = '44f3d23c5b0d95e005f0d4728255eee9843b8dd26d1fba547dd0fc88be73eb38'
FAILURE_POLICY = 'Retain unavailable scores and technical failures. Compare numerical quality only for valid paired outcomes; report failures separately, never impute a win.'
WIN_RULE = 'Utility difference strictly greater than zero; exact zero is a tie. No post-hoc tolerance.'
DEPENDENCIES = ('scripts/run_v20_agent_comparison.py', 'scripts/v20_benchmark_adapter.py',
    'scripts/v19_benchmark_adapter.py', 'scripts/run_v16_provider_followup.py')
LIMITATIONS = [
    'Seven fixed public sources, one fixed outer split and two engine seeds; public data may occur in pretraining. This does not establish SOTA, Grandmaster ability or a Boosters score.',
    'Live and disabled modes share the V20 source and ceilings; LLM calls, coding, research and review consume the live wall budget. A ceiling is not an instruction to exhaust time.',
    'The four previous-release controls expose aggregate deterministic-engine changes. Their source cannot implement V20 guards or the new secondary-fit cap; these capability differences are reported.',
    'All 32 completed attempts, including failures, precede one outer evaluation. Missing or changed completion evidence blocks evaluation; no automatic retry is allowed.',
    'Raw metric scales are never averaged. Two seeds on one split are not independent dataset replication; no significance or causal attribution is claimed.',
    'Silhouette measures fixed geometry, auxiliary ARI cannot replace it. Anomaly AUC measures agreement with semi-automatic reference annotations, not adjudicated fraud.',
    'Observed/charged token caps gate later calls; in-flight responses and unknown timeout usage are reported. Valid citations, code ancestry and inner gains do not establish outer gains.']


def write_new(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x') as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write('\n')


def safe_error(exc):
    return executor.redactor([os.environ.get('OPENAI_API_KEY', '')])(
        type(exc).__name__ + ': ' + str(exc))[:2000]


def settings(seed):
    return {**SETTINGS, 'seed': seed}


def schedule():
    jobs, batch = [], 0
    for case in CASES:
        for index, seed in enumerate(SEEDS):
            for mode in MODES:
                low = (mode == 'offline') == (index == 0)
                jobs.append({'case': case, 'seed': seed, 'mode': mode,
                    'cpus': '0-7' if low else '8-15', 'batch': batch})
            batch += 1
        if case in PREVIOUS_CASES:
            jobs.append({'case': case, 'seed': SEEDS[0], 'mode': 'previous_offline',
                         'cpus': '0-7', 'batch': batch})
            batch += 1
    return jobs


def job_id(job):
    return f"{job['seed']}/{job['mode']}/{job['case']}"


def fixed_manifest(path):
    manifest = executor.read_json(Path(path))
    entries = manifest.get('cases', [])
    if [r['metadata']['name'] for r in entries] != list(CASES):
        raise ValueError('All seven cases must appear in their preregistered order')
    for entry in entries:
        meta = entry['metadata']; adapter.validate_metadata(meta)
        if (Path(entry['case_directory']).name != meta['name']
                or meta.get('audit_labels_previously_revealed') is not False
                or meta.get('outer_split_seed') != SEEDS[0]
                or meta.get('planned_engine_seeds') != list(SEEDS)
                or meta.get('selection_based_on_agent_performance') is not False):
            raise ValueError('Input selection, exposure, seed or source identity differs')
    return manifest


def freeze(args):
    output = args.output_root.resolve()
    if output.exists():
        raise FileExistsError('Freeze requires a new root; partial freezes cannot be overwritten')
    manifest_path = args.manifest.resolve()
    fixed_manifest(manifest_path)
    archive, previous = args.archive.resolve(), args.previous_archive.resolve()
    executor.release_files(archive); executor.release_files(previous)
    provider = executor.provider_identity(require_key=True)
    if provider['model'] != MODEL or provider['provider_headers'] != 'opencode_go':
        raise ValueError('Expected live MiniMax through the fixed OpenCode Go provider')
    if executor.digest(previous) != PREVIOUS_SHA256:
        raise ValueError('Previous archive does not match its preregistered release hash')
    output.mkdir(parents=True)
    protocols = {}
    for seed in SEEDS:
        numeric = {k: v for k, v in settings(seed).items() if k not in {'policy', 'llm_loop', 'llm_features'}}
        executor.freeze(argparse.Namespace(manifest=manifest_path, archive=archive, previous_archive=previous,
            case=None, output_root=output / 'executors' / str(seed), **numeric))
        path = output / 'executors' / str(seed) / 'protocol.json'
        protocols[str(seed)] = {'path': str(path), 'sha256': executor.digest(path)}
    plan = {'schema_version': 1, 'purpose': PURPOSE, 'created_utc': executor.utc(),
        'manifest': str(manifest_path), 'manifest_sha256': executor.digest(manifest_path),
        'archive': str(archive), 'archive_sha256': executor.digest(archive),
        'previous_archive': str(previous), 'previous_archive_sha256': executor.digest(previous),
        'executor_protocols': protocols, 'dependency_sha256': {p: executor.digest(ROOT / p) for p in DEPENDENCIES},
        'provider': provider, 'settings_without_seed': SETTINGS, 'engine_seeds': list(SEEDS),
        'cases': list(CASES), 'previous_cases': list(PREVIOUS_CASES), 'schedule': schedule(),
        'expected_attempts': 32, 'current_attempts': 28, 'previous_attempts': 4,
        'max_secondary_fits_current': SECONDARY_FITS, 'previous_secondary_cap_supported': False,
        'current_toolkit_enabled': True, 'outer_split_seed': SEEDS[0],
        'outer_label_policy': 'All 32 final receipts including failures, then one exclusive evaluation. No source/input/settings changes or same-ID retries.',
        'quality_gain_required': False, 'old_results_reused': False, 'credentials_saved': False,
        'failure_policy': FAILURE_POLICY, 'win_rule': WIN_RULE,
        'limits_are_ceilings': True, 'limitations': LIMITATIONS}
    write_new(output / 'comparison_plan.json', plan)
    verify(output / 'comparison_plan.json')
    print(json.dumps({'plan': str(output / 'comparison_plan.json'), 'attempts': 32,
        'archive_sha256': plan['archive_sha256'], 'outer_labels_opened': False}))
    return 0


def verify(path):
    path = Path(path).resolve(); plan = executor.read_json(path)
    expected = {'schema_version': 1, 'purpose': PURPOSE, 'settings_without_seed': SETTINGS,
        'engine_seeds': list(SEEDS), 'cases': list(CASES), 'previous_cases': list(PREVIOUS_CASES),
        'schedule': schedule(), 'expected_attempts': 32, 'current_attempts': 28, 'previous_attempts': 4,
        'max_secondary_fits_current': SECONDARY_FITS, 'previous_secondary_cap_supported': False,
        'current_toolkit_enabled': True, 'outer_split_seed': SEEDS[0], 'quality_gain_required': False,
        'old_results_reused': False, 'credentials_saved': False, 'limits_are_ceilings': True, 'limitations': LIMITATIONS}
    expected.update(previous_archive_sha256=PREVIOUS_SHA256, failure_policy=FAILURE_POLICY, win_rule=WIN_RULE)
    if (any(plan.get(k) != v for k, v in expected.items())
            or set(plan.get('dependency_sha256', {})) != set(DEPENDENCIES)
            or set(plan.get('executor_protocols', {})) != {str(s) for s in SEEDS}):
        raise ValueError('Plan differs from the fixed 32-attempt comparison')
    for key in ('manifest', 'archive', 'previous_archive'):
        if executor.digest(plan[key]) != plan[key + '_sha256']:
            raise ValueError('Frozen source/input changed: ' + key)
    for key, value in plan['dependency_sha256'].items():
        if executor.digest(ROOT / key) != value:
            raise ValueError('Frozen runner dependency changed: ' + key)
    fixed_manifest(plan['manifest'])
    if plan['provider']['model'] != MODEL or plan['provider']['provider_headers'] != 'opencode_go':
        raise ValueError('Provider contract changed')
    executions = {}
    for seed in SEEDS:
        item = plan['executor_protocols'][str(seed)]; pp = Path(item['path'])
        if pp != path.parent / 'executors' / str(seed) / 'protocol.json' or executor.digest(pp) != item['sha256']:
            raise ValueError('Executor protocol origin changed')
        execution = executor.verify_protocol(pp)
        if (execution['settings'] != settings(seed) or execution['provider'] != plan['provider']
                or list(execution['cases']) != list(CASES)
                or any(execution[k] != plan[k] for k in ('archive', 'archive_sha256', 'previous_archive',
                    'previous_archive_sha256', 'manifest', 'manifest_sha256'))):
            raise ValueError('Executor source, inputs, resources or provider differ')
        executions[seed] = execution
    return plan, executions


class ControlledSubprocess:
    def __init__(self, delegate, job, destination):
        self.delegate, self.job, self.destination = delegate, job, Path(destination)
        self.injections = 0

    def __getattr__(self, name):
        return getattr(self.delegate, name)

    def Popen(self, command, **kwargs):
        job = self.job
        if command != ['taskset', '-c', job['cpus'], sys.executable, 'solution.py', 'task.md'] or self.injections:
            raise ValueError('Unexpected subprocess at the trusted environment boundary')
        env = dict(kwargs['env']); live = job['mode'] == 'adaptive'
        if (env.get('FRANKEN_LLM') != str(int(live)) or 'FRANKEN_LLM_TOOLKIT' in env
                or 'FRANKEN_MAX_SECONDARY_FITS' in env
                or (not live and any(k.startswith('OPENAI_') for k in env))):
            raise ValueError('Legacy environment is not the declared true-on/off mode')
        env['FRANKEN_LLM_TOOLKIT'] = '1'
        if job['mode'] != 'previous_offline':
            env['FRANKEN_MAX_SECONDARY_FITS'] = str(SECONDARY_FITS)
        kwargs['env'] = env
        controlled = {k: v for k, v in env.items() if k.startswith('FRANKEN_') or k in
            ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS')}
        write_new(self.destination, {'job': job, 'command': command, 'controlled_environment': controlled,
            'llm_enabled': live, 'toolkit_enabled': True, 'secondary_cap_supported': job['mode'] != 'previous_offline'})
        self.injections += 1
        return self.delegate.Popen(command, **kwargs)


def run_directory(plan, job):
    return Path(plan['executor_protocols'][str(job['seed'])]['path']).parent / 'runs' / job['mode'] / job['case']


def artifact_hashes(directory):
    directory = Path(directory)
    paths = [p for p in directory.rglob('*') if p.is_file() and
        (p.suffix in {'.json', '.jsonl', '.log'} or p == directory / 'task/submission.csv')]
    if any(not p.resolve().is_relative_to(directory.resolve()) for p in paths):
        raise ValueError('Run evidence escapes its declared directory')
    return {str(p.relative_to(directory)): executor.digest(p) for p in sorted(paths)}


def execution_evidence(directory, job):
    directory = Path(directory); live = job['mode'] == 'adaptive'; errors = []
    report = executor.read_json(directory / 'task/frankenml_report.json') or {}
    usage = report.get('llm_usage') or {}
    events = []
    for path in sorted((directory / 'task/frankenml_runs').glob('*/llm_events.jsonl')):
        events += executor.jsonl(path)
    journal = []
    for path in sorted((directory / 'task/frankenml_runs').glob('*/events.jsonl')):
        journal += executor.jsonl(path)
    configurations = [e for e in events if e.get('event') == 'configuration']
    if len(configurations) != 1:
        errors.append('exactly_one_planner_configuration_required')
    for row in [usage, *configurations]:
        if (row.get('enabled') is not live or row.get('toolkit_enabled') is not True
                or row.get('max_calls') != 12 or row.get('max_output_tokens') != 64000):
            errors.append('planner_mode_or_budget_mismatch')
    if live and any(e.get('model') != MODEL or e.get('configured') is not True for e in configurations):
        errors.append('live_provider_configuration_mismatch')
    if not live and (usage.get('calls_attempted') != 0 or usage.get('http_successful_calls') != 0
            or usage.get('successful_calls') != 0
            or any(e.get('event') in {'request', 'response', 'response_raw'} for e in events)):
        errors.append('disabled_mode_has_provider_activity_or_missing_zero_counters')
    requests, outputs = [], set()
    for path in sorted((directory / 'task/frankenml_runs').glob('*/**/request.json')):
        request = executor.read_json(path)
        if not isinstance(request, dict) or 'candidate' not in request or 'work_dir' not in request:
            continue
        row = {'path': str(path.relative_to(directory)), 'toolkit_enabled': request.get('toolkit_enabled')}
        if row['toolkit_enabled'] is not True:
            errors.append('worker_request_toolkit_flag_mismatch')
        if request.get('seed') != job['seed'] or request.get('threads') != SETTINGS['threads']:
            errors.append('worker_seed_or_threads_mismatch')
        output = path.with_name('result.json')
        row['result_exists'] = output.exists()
        if output.exists():
            outputs.add(output)
            if executor.read_json(output).get('toolkit_enabled') is not True:
                errors.append('worker_result_toolkit_flag_mismatch')
        requests.append(row)
    for path in (directory / 'task/frankenml_runs').glob('*/**/result.json'):
        value = executor.read_json(path)
        if path not in outputs and isinstance(value, dict) and any(k in value for k in ('actual_training_rows', 'toolkit_enabled')):
            errors.append('orphan_worker_result')
    if not requests or not outputs:
        errors.append('no_completed_trusted_workers')
    trials = executor.read_json(directory / 'trials.json') or []
    research = executor.read_json(directory / 'research_results.json') or []
    actual = sum(r.get('actual_model_fits', 0) for r in research)
    cached = sum(r.get('reused_model_fits', 0) for r in research)
    primary = [r for r in trials if r.get('purpose', 'primary_search') == 'primary_search']
    refits = executor.read_json(directory / 'refits.json') or []
    secondary = executor.read_json(directory / 'research_fit_evidence.json') or []
    if report.get('trials_attempted') != len(primary) or len(primary) > 72:
        errors.append('primary_trial_count_mismatch')
    cap = report.get('secondary_fit_budget')
    if job['mode'] != 'previous_offline' and (not isinstance(cap, dict)
            or cap.get('limit') != SECONDARY_FITS or cap.get('actual') != actual
            or cap.get('cache_hits') != cached or not 0 <= actual <= SECONDARY_FITS):
        errors.append('secondary_physical_fit_cap_or_counts_mismatch')
    return {'passed': not errors, 'errors': errors, 'llm_enabled': live, 'toolkit_enabled': True,
        'configurations': configurations, 'worker_requests': len(requests), 'worker_results': len(outputs),
        'primary_attempts': len(primary), 'primary_successful': sum(r.get('status') == 'ok' for r in primary),
        'primary_workers_started': sum(r.get('worker_started') is True for r in primary),
        'secondary_actual_fits': actual, 'secondary_cache_hits': cached,
        'secondary_workers_started': sum(r.get('worker_started') is True for r in secondary),
        'secondary_cap_supported': job['mode'] != 'previous_offline', 'secondary_fit_budget': cap,
        'full_refits_successful': report.get('refits_successful'),
        'full_refit_attempts': len(refits), 'full_refit_workers_started': sum(r.get('worker_started') is True for r in refits),
        'treatment_received': bool(live and usage.get('calls_attempted', 0) > 0
                                   and any(e.get('event') == 'request' for e in events)),
        'provider_failures': [{k: e.get(k) for k in ('call', 'purpose', 'status', 'http_status', 'exception_type')}
                              for e in events if e.get('event') == 'response' and e.get('status') != 'ok'],
        'requested_llm': report.get('requested_llm'),
        'effective_llm_disabled_reason': report.get('effective_llm_disabled_reason'),
        'stopping_evidence': [e for e in journal if e.get('event') in {'search_exhausted', 'finished'}][-2:],
        'primary_cap_reached': len(primary) == SETTINGS['trials'],
        'initial_builtin_prefix': [r.get('semantic_fingerprint') for r in primary[:3]
                                   if r.get('origin', (r.get('candidate') or {}).get('origin', 'builtin')) == 'builtin']}


def budget_matches(result, job):
    runtime = result.get('runtime') or {}; a, b = map(int, job['cpus'].split('-'))
    return (runtime.get('budget_seconds') == 10620 and runtime.get('threads') == 8
        and runtime.get('memory_limit_mb') == 26000 and runtime.get('affinity_cpus') == list(range(a, b + 1)))


def agent_receipt(path, plan, executions, job, returncode, error):
    directory = run_directory(plan, job); row = None; origin_error = None
    try:
        row = origin_receipt(plan['executor_protocols'][str(job['seed'])]['path'],
            executions[job['seed']], job['case'], job['mode'])
    except Exception as exc:
        origin_error = safe_error(exc)
    try:
        evidence = execution_evidence(directory, job)
    except Exception as exc:
        evidence = {'passed': False, 'errors': [safe_error(exc)]}
    injection = Path(path).resolve().parent / 'receipts' / job_id(job) / 'environment_injection.json'
    observed = executor.read_json(injection) if injection.exists() else None
    env = (observed or {}).get('controlled_environment') or {}
    injected = (isinstance(observed, dict) and observed.get('job') == job
        and observed.get('llm_enabled') is (job['mode'] == 'adaptive')
        and env.get('FRANKEN_LLM') == str(int(job['mode'] == 'adaptive'))
        and env.get('FRANKEN_LLM_TOOLKIT') == '1'
        and (env.get('FRANKEN_MAX_SECONDARY_FITS') == str(SECONDARY_FITS)
             if job['mode'] != 'previous_offline' else 'FRANKEN_MAX_SECONDARY_FITS' not in env))
    passed = (error is None and returncode == 0 and row is not None
        and row['result'].get('passed_pre_outer') is True and evidence['passed'] and injected
        and budget_matches(row['result'], job))
    return {'schema_version': 1, 'job': job, 'completed': True, 'passed': passed,
        'failure_retained': not passed, 'returncode': returncode, 'error': error, 'origin_error': origin_error,
        'origin_available': row is not None, 'plan_sha256': executor.digest(path),
        'archive_sha256': plan['previous_archive_sha256'] if job['mode'] == 'previous_offline' else plan['archive_sha256'],
        'executor_protocol_sha256': plan['executor_protocols'][str(job['seed'])]['sha256'],
        'outer_labels_opened': False, 'run_directory': str(directory), 'evidence': evidence,
        'environment_injection_sha256': executor.digest(injection) if injection.exists() else None,
        'injection_verified': injected, 'artifacts_sha256': artifact_hashes(directory)}


def run(args):
    plan, executions = verify(args.protocol)
    matches = [j for j in schedule() if (j['case'], j['seed'], j['mode']) == (args.case, args.seed, args.mode)]
    if len(matches) != 1 or args.cpus != matches[0]['cpus']:
        raise ValueError('Attempt does not match the frozen schedule')
    job = matches[0]
    if job['mode'] == 'adaptive' and executor.provider_identity(require_key=True) != plan['provider']:
        raise ValueError('Provider differs from frozen identity')
    attempt = args.protocol.resolve().parent / 'receipts' / job_id(job)
    write_new(attempt / 'attempt_started.json', {'job': job, 'started_utc': executor.utc(),
        'plan_sha256': executor.digest(args.protocol)})
    previous = executor.subprocess, executor.prediction_frame, executor.audit_research, executor.audit_llm
    code, error = 2, None
    try:
        executor.subprocess = ControlledSubprocess(previous[0], job, attempt / 'environment_injection.json')
        executor.prediction_frame, executor.audit_research = adapter.prediction_frame, adapter.audit_research
        executor.audit_llm = adapter.audit_llm
        code = executor.run(argparse.Namespace(protocol=Path(plan['executor_protocols'][str(args.seed)]['path']),
            case=args.case, mode=args.mode, cpus=args.cpus))
    except Exception as exc:
        error = safe_error(exc)
    finally:
        executor.subprocess, executor.prediction_frame, executor.audit_research, executor.audit_llm = previous
    receipt = agent_receipt(args.protocol, plan, executions, job, code, error)
    write_new(attempt / 'harness_receipt.json', receipt)
    print(json.dumps({'job': job, 'passed': receipt['passed'], 'origin_available': receipt['origin_available']}))
    return 0 if receipt['passed'] else 1


def completed(path, plan, executions):
    """Missing completion blocks labels; explicit failed completions are retained."""
    outcomes = {}
    for job in schedule():
        receipt_path = Path(path).resolve().parent / 'receipts' / job_id(job) / 'harness_receipt.json'
        saved = executor.read_json(receipt_path)
        if not isinstance(saved, dict) or saved.get('completed') is not True:
            raise ValueError('All 32 attempts must have final completion receipts')
        expected = agent_receipt(path, plan, executions, job, saved['returncode'], saved['error'])
        if saved != expected:
            raise ValueError('Changed completion evidence: ' + job_id(job))
        row = None
        if saved['origin_available']:
            pp = plan['executor_protocols'][str(job['seed'])]['path']
            row = origin_receipt(pp, executions[job['seed']], job['case'], job['mode'])
            launch = executor.read_json(Path(row['result_path']).parent / 'launch.json')
            expected_launch = {'settings': settings(job['seed']), 'cpus': job['cpus'],
                'protocol_sha256': plan['executor_protocols'][str(job['seed'])]['sha256'],
                'archive_sha256': saved['archive_sha256'], 'case': job['case'], 'mode': job['mode']}
            if any(launch.get(k) != v for k, v in expected_launch.items()):
                raise ValueError('Launch differs from the frozen job')
        outcomes[job_id(job)] = {'receipt': saved, 'origin': row, 'receipt_sha256': executor.digest(receipt_path)}
    return outcomes


def activity(origin, receipt):
    result = origin['result'] if origin else {}; report = result.get('report') or {}
    usage = report.get('llm_usage') or {}
    return {'wall_seconds': result.get('wall_seconds'), **receipt['evidence'],
        'api_attempts': usage.get('calls_attempted'), 'valid_api_responses': usage.get('successful_calls'),
        'observed_completion_tokens': usage.get('completion_tokens_observed'),
        'output_budget_charged': usage.get('output_budget_charged'),
        'calls_without_complete_usage': usage.get('calls_without_complete_usage'),
        'runtime_status': (result.get('runtime') or {}).get('status'),
        'selection': report.get('selection'), 'confirmation': report.get('supervised_confirmation'),
        'limits_are_ceilings': True}


def evaluate(args):
    import numpy as np
    import pandas as pd
    plan, executions = verify(args.protocol)
    outcomes = completed(args.protocol, plan, executions)
    root = args.protocol.resolve().parent
    if (root / 'comparison.json').exists():
        raise FileExistsError('Comparison already exists')
    write_new(root / 'evaluation_started.json', {'started_utc': executor.utc(),
        'plan_sha256': executor.digest(args.protocol), 'all_32_completed_before_labels': True})
    rows = []
    for case in CASES:
        info = executions[SEEDS[0]]['cases'][case]; meta = info['metadata']; case_error = None
        try:
            train = pd.read_csv(Path(info['path']) / 'data/train.csv', dtype={'row_id': str})
            with np.load(info['evaluator_path'], allow_pickle=False) as labels:
                truth, ids = labels['y_true'], labels['row_ids'].astype(str)
        except Exception as exc:
            case_error = safe_error(exc)
        entry = {'case': case, 'task_type': meta['task_type'], 'metric': meta['metric'], 'runs': [], 'pairs': []}
        by_key = {}
        for job in [j for j in schedule() if j['case'] == case]:
            item = outcomes[job_id(job)]; origin = item['origin']; error = case_error; scores = {}
            if error is None:
                try:
                    if origin is None or not origin['prediction_sha256']:
                        raise ValueError('Completed attempt has no usable frozen prediction')
                    pred, test, _, columns = adapter.prediction_frame(origin['prediction_path'], info)
                    if not np.array_equal(test['row_id'].astype(str), ids):
                        raise ValueError('Evaluator IDs differ from frozen prediction order')
                    scores = adapter.metric_values(meta, truth, pred[columns].to_numpy(), train, test)
                except Exception as exc:
                    error = safe_error(exc)
            row = {'job': job, 'outer_metrics': scores, 'error': error,
                'passed_pre_outer': item['receipt']['passed'], 'passed': item['receipt']['passed'] and error is None,
                'receipt_sha256': item['receipt_sha256'], 'activity': activity(origin, item['receipt']),
                'split_hash': ((origin or {}).get('result', {}).get('report') or {}).get('split_hash')}
            entry['runs'].append(row); by_key[(job['seed'], job['mode'])] = row
        sign = -1 if meta['metric'] == 'rmse' else 1
        for seed in SEEDS:
            off, on = (by_key[(seed, mode)] for mode in MODES)
            split = off['split_hash'] is not None and off['split_hash'] == on['split_hash']
            a, b = off['activity'].get('initial_builtin_prefix'), on['activity'].get('initial_builtin_prefix')
            prefix = bool(a) and a == b and all(isinstance(v, str) and v for v in a)
            treatment = on['activity'].get('treatment_received') is True
            pair = {'seed': seed, 'same_inner_split': split, 'same_first_builtin_prefix': prefix,
                'live_treatment_received': treatment,
                'paired_quality_available': bool(off['passed'] and on['passed'] and split and prefix and treatment)}
            if pair['paired_quality_available']:
                gain = sign * (on['outer_metrics'][meta['metric']] - off['outer_metrics'][meta['metric']])
                pair.update(utility_gain=gain, outcome='better' if gain > 0 else 'worse' if gain < 0 else 'tie')
            else:
                pair['outcome'] = 'unavailable_or_failed'
            entry['pairs'].append(pair)
        valid = [p['utility_gain'] for p in entry['pairs'] if p['paired_quality_available']]
        entry['two_seed_summary'] = {'available_pairs': len(valid),
            'mean_utility_gain': sum(valid)/2 if len(valid) == 2 else None,
            'both_seeds_improve': all(v > 0 for v in valid) if len(valid) == 2 else None}
        if case in PREVIOUS_CASES:
            current, old = by_key[(SEEDS[0], 'offline')], by_key[(SEEDS[0], 'previous_offline')]
            entry['current_vs_previous_offline'] = {'scope': 'different engine guards may change inner split; same outer inputs/resources',
                'quality_available': current['passed'] and old['passed']}
            if current['passed'] and old['passed']:
                entry['current_vs_previous_offline']['utility_gain'] = sign * (
                    current['outer_metrics'][meta['metric']] - old['outer_metrics'][meta['metric']])
        rows.append(entry)
        executor.write_json(root / 'evaluation_progress.json', {'completed_cases': rows})
    gates = {'all_32_completed_before_labels': True,
        'all_attempts_technically_valid': all(r['passed'] for c in rows for r in c['runs']),
        'all_live_treatments_received': all(p['live_treatment_received'] for c in rows for p in c['pairs']),
        'same_current_inner_splits_and_prefixes': all(p['same_inner_split'] and p['same_first_builtin_prefix'] for c in rows for p in c['pairs'])}
    result = {'plan_sha256': executor.digest(args.protocol), 'evaluated_utc': executor.utc(),
        'archive_sha256': plan['archive_sha256'], 'previous_archive_sha256': plan['previous_archive_sha256'],
        'provider': plan['provider'], 'gates': gates, 'passed': all(gates.values()), 'quality_gain_required': False,
        'cases': rows, 'limitations': LIMITATIONS, 'settings_without_seed': SETTINGS, 'seeds': list(SEEDS)}
    write_new(root / 'comparison.json', result)
    print(json.dumps({'comparison': str(root / 'comparison.json'), 'gates': gates}))
    return 0 if result['passed'] else 1


def suite(args):
    plan, _ = verify(args.protocol); root = args.protocol.resolve().parent
    write_new(root / 'suite_started.json', {'started_utc': executor.utc(), 'plan_sha256': executor.digest(args.protocol)})
    outcomes = []
    for batch in sorted({j['batch'] for j in schedule()}):
        children = []
        for job in [j for j in schedule() if j['batch'] == batch]:
            log = (root / ('driver_' + job_id(job).replace('/', '_') + '.log')).open('x')
            command = [sys.executable, str(Path(__file__).resolve()), 'run', '--protocol', str(args.protocol.resolve()),
                '--case', job['case'], '--seed', str(job['seed']), '--mode', job['mode'], '--cpus', job['cpus']]
            children.append((job, subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT), log))
        for job, process, log in children:
            code = process.wait(); log.close()
            outcomes.append({'job': job, 'returncode': code})
            executor.write_json(root / 'suite_progress.json', {'outcomes': outcomes})
        # A killed supervisor is incomplete, never silently retried or skipped.
        for job, _, _ in children:
            receipt = executor.read_json(root / 'receipts' / job_id(job) / 'harness_receipt.json')
            if not isinstance(receipt, dict) or receipt.get('completed') is not True:
                raise ValueError('Dispatcher stopped after incomplete attempt: ' + job_id(job))
    completed(args.protocol, *verify(args.protocol))
    write_new(root / 'suite_completed.json', {'completed_utc': executor.utc(), 'outcomes': outcomes,
        'outer_labels_opened': False, 'all_32_completed': True})
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__); commands = parser.add_subparsers(dest='command', required=True)
    p = commands.add_parser('freeze')
    for name in ('manifest', 'archive', 'previous-archive', 'output-root'):
        p.add_argument('--' + name, type=Path, required=True)
    p = commands.add_parser('run'); p.add_argument('--protocol', type=Path, required=True)
    p.add_argument('--case', choices=CASES, required=True); p.add_argument('--seed', type=int, choices=SEEDS, required=True)
    p.add_argument('--mode', choices=(*MODES, 'previous_offline'), required=True); p.add_argument('--cpus', required=True)
    for name in ('validate', 'evaluate', 'suite'):
        p = commands.add_parser(name); p.add_argument('--protocol', type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        if args.command == 'validate':
            verify(args.protocol); print(json.dumps({'valid': True, 'attempts': 32, 'outer_labels_opened': False})); return 0
        return {'freeze': freeze, 'run': run, 'evaluate': evaluate, 'suite': suite}[args.command](args)
    except Exception as exc:
        print(json.dumps({'error': safe_error(exc)}), file=sys.stderr); return 2


if __name__ == '__main__':
    raise SystemExit(main())
