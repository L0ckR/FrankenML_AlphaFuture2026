#!/usr/bin/env python3
"""Two new fixed v7 offline attempts against existing v17 diagnostic controls.

These development partitions were exposed previously. Freeze source/input bytes
before reading old v17 result records. Run sequentially on CPUs 0-7 only after
the public-input v7 classification control finishes. Both new attempts must
finish before this evaluator opens either previously revealed answer array.
Old ZIPs, runners, protocols and results remain immutable; no tuning or reruns.
"""
from __future__ import annotations

import argparse
import copy
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'scripts'))
import run_v16_transfer as executor
import run_v17_full_budget as previous
from run_v16_provider_followup import origin_receipt

CASES = ('original_regression', 'original_classification_shift')
CPUS = '0-7'
V7_SHA = 'fcd4f214025559640117dbdf200c1ee5fd11aca23e7ab1358e810931d2193a35'
V17_SHA = '969dc9d68767cdb3f7f5eda2a69f431b7facfd7aaf1fce8adea7e501b0e66210'
PURPOSE = 'v7_equal_budget_against_existing_v17_offline_development_diagnostics'
DEFAULT_SOURCE = ROOT / 'experiments/v17_full_budget_20261021/comparison_plan.json'
DEFAULT_ROOT = Path(__file__).resolve().parent / 'v7_diagnostics'
PUBLIC_DONE = Path(__file__).resolve().parent / 'public_controls/v7/classification/result.json'
DEPENDENCIES = ('scripts/run_v16_transfer.py', 'scripts/run_v15_llm_benchmark.py',
                'scripts/run_external_benchmark.py', 'scripts/run_v16_provider_followup.py',
                'scripts/run_v17_full_budget.py')
BASE_CHECKS = ('exit_zero', 'run_artifacts_readable', 'wall_budget', 'source_hashes_match_archive',
               'inputs_match_protocol', 'submission_verified', 'runtime_csv_hash_matches',
               'task_type_matches', 'metric_matches', 'csv_contract')


def exclusive_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x') as handle:
        json.dump(value, handle, indent=2, ensure_ascii=False, allow_nan=False)
        handle.write('\n')


def same_inputs_settings(old, new):
    changed = {'created_utc', 'archive', 'archive_sha256', 'previous_archive', 'previous_archive_sha256'}
    return {k: v for k, v in old.items() if k not in changed} == {k: v for k, v in new.items() if k not in changed}


def freeze(args):
    source_path = args.source_plan.resolve()
    source_plan, old = previous.verify(source_path)
    if old['archive_sha256'] != V17_SHA or set(old['cases']) != set(CASES):
        raise ValueError('Expected both exact v17 original diagnostic cases')
    for case in CASES:
        expected_path = ROOT / '.local_setup/v16_original/cases' / case
        if Path(old['cases'][case]['path']).resolve() != expected_path.resolve():
            raise ValueError('Unexpected diagnostic case path')
    archive = args.archive.resolve()
    if executor.digest(archive) != V7_SHA:
        raise ValueError('Expected unchanged last-good v7 flat archive')
    executor.release_files(archive)
    output = args.output_root.resolve()
    if output.exists():
        raise FileExistsError('Every new attempt needs an unused root; no overwrite or rerun')
    output.mkdir(parents=True)
    execution = copy.deepcopy(old)
    execution.update(created_utc=executor.utc(), archive=str(archive), archive_sha256=V7_SHA,
                     previous_archive=str(archive), previous_archive_sha256=V7_SHA)
    if not same_inputs_settings(old, execution):
        raise ValueError('Unexpected setting/input change')
    execution_path = output / 'protocol.json'
    exclusive_json(execution_path, execution)
    executor.verify_protocol(execution_path)
    source_freeze = {'purpose': PURPOSE, 'created_utc': executor.utc(),
        'runner_sha256': executor.digest(__file__),
        'dependency_sha256': {name: executor.digest(ROOT / name) for name in DEPENDENCIES},
        'source_plan': str(source_path), 'source_plan_sha256': executor.digest(source_path),
        'source_protocol': source_plan['executor_protocol'],
        'source_protocol_sha256': executor.digest(source_plan['executor_protocol']),
        'executor_protocol': str(execution_path), 'executor_protocol_sha256': executor.digest(execution_path),
        'new_archive_sha256': V7_SHA, 'previous_archive_sha256': V17_SHA,
        'settings': execution['settings'], 'cases': list(CASES), 'cpus': CPUS,
        'case_input_sha256': {case: execution['cases'][case]['input_sha256'] for case in CASES},
        'evaluator_sha256': {case: execution['cases'][case]['evaluator_sha256'] for case in CASES},
        'v17_results_read': False, 'outer_labels_loaded': False, 'llm_enabled': False,
        'scope': 'Previously revealed original-task development diagnostics; one fixed seed, no fresh holdout or platform score.'}
    # This receipt is committed to disk before origin_receipt reads old results.
    exclusive_json(output / 'source_input_freeze.json', source_freeze)
    origins = []
    for case in CASES:
        row = origin_receipt(source_plan['executor_protocol'], old, case, 'offline')
        check_launch(row, old['settings'], source_plan['executor_protocol_sha256'], V17_SHA, case)
        origins.append({'case': case, 'version': 'v17', 'origin': 'reused_existing_offline_control',
                        **{k: row[k] for k in ('result_path', 'receipt_path', 'prediction_path',
                                              'result_sha256', 'receipt_sha256', 'prediction_sha256')}})
    plan = {**source_freeze, 'source_input_freeze_sha256': executor.digest(output / 'source_input_freeze.json'),
        'created_utc': executor.utc(), 'v17_results_read': True, 'new_attempts': 2,
        'old_v17_origins': origins, 'required_new_runs': [{'case': case, 'mode': 'offline', 'cpus': CPUS} for case in CASES],
        'public_v7_classification_must_finish': str(PUBLIC_DONE),
        'quality_gain_required': False, 'raw_labels_exported': False,
        'legacy_executor_compatibility': 'Only offline runs are required. Other legacy slots and legacy evaluate/completed_runs are unused; their completion is not claimed.',
        'limitations': [
            'The original diagnostic holdout labels and prior v17 scores were exposed in earlier development. This is an explicitly retrospective development comparison, not a fresh independent holdout.',
            'V7 uses the exact old ZIP but the same 72-trial/adaptive-scheduling/seed settings as the existing v17 offline control; this is not a replay of v7 shipped defaults or the historical platform run.',
            'No API is used. This isolates offline version behavior and does not reproduce the organizer model, provider latency, API outcomes or hidden platform tasks.',
            'The previous v17 controls retain their old execution times, exact origins and prediction hashes. New v7 controls run sequentially; shared-machine temporal effects are not isolated.',
            'Both v7 completions, including failed attempts, must freeze predictions before any answer array is loaded. Failed or incomplete refits remain explicit; no further archive, seed or recipe is selected from these metrics.',
            '10620 seconds and 72 trials are ceilings. Different early stops are reported; equal limits do not guarantee equal search trajectories or compute usage.',
            'Modern effective_config/refit_plan fields are not requirements for v7. Checkpoints, CSV identity and full-refit provenance use the release-supported runtime contract.']}
    exclusive_json(output / 'comparison_plan.json', plan)
    print(json.dumps({'plan': str(output / 'comparison_plan.json'), 'new_attempts': 2,
                      'llm_enabled': False, 'fits_started': False}))
    return 0


def verify(path):
    path = Path(path).resolve()
    plan = executor.read_json(path)
    if (plan.get('purpose') != PURPOSE or plan.get('cases') != list(CASES)
            or plan.get('new_attempts') != 2 or plan.get('cpus') != CPUS
            or plan.get('new_archive_sha256') != V7_SHA or plan.get('previous_archive_sha256') != V17_SHA
            or plan.get('llm_enabled') is not False or plan.get('outer_labels_loaded') is not False
            or set(plan.get('dependency_sha256', {})) != set(DEPENDENCIES)):
        raise ValueError('Not the frozen two-attempt v7 diagnostic plan')
    if Path(plan['executor_protocol']) != path.parent / 'protocol.json':
        raise ValueError('Executor protocol must belong to this comparison')
    sources = [(Path(__file__), plan['runner_sha256']),
               (Path(plan['source_plan']), plan['source_plan_sha256']),
               (Path(plan['source_protocol']), plan['source_protocol_sha256']),
               (Path(plan['executor_protocol']), plan['executor_protocol_sha256']),
               (path.parent / 'source_input_freeze.json', plan['source_input_freeze_sha256'])]
    sources += [(ROOT / name, sha) for name, sha in plan['dependency_sha256'].items()]
    for filename, expected in sources:
        if executor.digest(filename) != expected:
            raise ValueError('Frozen dependency changed: ' + str(filename))
    _, old = previous.verify(Path(plan['source_plan']))
    new = executor.verify_protocol(Path(plan['executor_protocol']))
    if (new['archive_sha256'] != V7_SHA or new['previous_archive_sha256'] != V7_SHA
            or old['archive_sha256'] != V17_SHA or new['settings'] != plan['settings']
            or not same_inputs_settings(old, new)):
        raise ValueError('Inputs, settings or release identity differ')
    if (plan.get('required_new_runs') != [{'case': case, 'mode': 'offline', 'cpus': CPUS} for case in CASES]
            or plan.get('public_v7_classification_must_finish') != str(PUBLIC_DONE)):
        raise ValueError('Run schedule/CPU-release gate changed')
    return plan, new, old


def check_launch(row, settings, protocol_sha, archive_sha, case):
    launch = executor.read_json(Path(row['result_path']).parent / 'launch.json')
    if (launch.get('settings') != settings or launch.get('cpus') != CPUS
            or launch.get('protocol_sha256') != protocol_sha or launch.get('archive_sha256') != archive_sha
            or launch.get('case') != case or launch.get('mode') != 'offline'):
        raise ValueError('Run launch differs from the fixed comparison contract: ' + case)


def seal_new_origin(path, plan, row, case):
    return {'case': case, 'version': 'v7', 'completed': True, 'outer_labels_loaded': False,
            'plan_sha256': executor.digest(path),
            **{key: row[key] for key in ('result_sha256', 'receipt_sha256', 'prediction_sha256')}}


def run(args):
    plan, new, _ = verify(args.protocol)
    release = executor.read_json(PUBLIC_DONE)
    if (release.get('version') != 'v7' or release.get('case') != 'classification'
            or not isinstance(release.get('returncode'), int)):
        raise ValueError('CPU0-7 is reserved until the v7 public classification process finishes')
    root = args.protocol.resolve().parent
    exclusive_json(root / 'run_started.json', {'plan_sha256': executor.digest(args.protocol),
        'started_utc': executor.utc(), 'public_completion_sha256': executor.digest(PUBLIC_DONE),
        'sequential_cpus': CPUS, 'outer_labels_loaded': False})
    outcomes = []
    for case in CASES:
        verify(args.protocol)
        code = executor.run(argparse.Namespace(protocol=Path(plan['executor_protocol']), case=case,
                                               mode='offline', cpus=CPUS))
        row = origin_receipt(plan['executor_protocol'], new, case, 'offline')
        exclusive_json(Path(row['result_path']).parent / 'control_receipt.json',
                       seal_new_origin(args.protocol, plan, row, case))
        outcomes.append({'case': case, 'executor_returncode': code,
                         'completed': True, 'prediction_sha256': row['prediction_sha256']})
        executor.write_json(root / 'run_progress.json', {'attempts': outcomes, 'outer_labels_loaded': False})
    exclusive_json(root / 'run_finished.json', {'attempts': outcomes, 'outer_labels_loaded': False})
    return 0 if all(row['executor_returncode'] == 0 for row in outcomes) else 1


def completed(path, plan, new, old):
    rows = {}
    origins = plan.get('old_v17_origins', [])
    if len(origins) != len(CASES) or {row.get('case') for row in origins} != set(CASES):
        raise ValueError('Incomplete prior-control origin manifest')
    for case in CASES:
        row = origin_receipt(plan['executor_protocol'], new, case, 'offline')
        check_launch(row, plan['settings'], plan['executor_protocol_sha256'], V7_SHA, case)
        saved = executor.read_json(Path(row['result_path']).parent / 'control_receipt.json')
        if (saved != seal_new_origin(path, plan, row, case) or saved.get('completed') is not True
                or saved.get('outer_labels_loaded') is not False):
            raise ValueError('Missing/changed new v7 completion: ' + case)
        rows[(case, 'v7')] = row
        prior = origin_receipt(plan['source_protocol'], old, case, 'offline')
        expected = next(x for x in origins if x['case'] == case)
        if (expected.get('version') != 'v17' or expected.get('origin') != 'reused_existing_offline_control'
                or any(expected.get(k) != prior[k] for k in ('result_path', 'receipt_path', 'prediction_path',
                                                             'result_sha256', 'receipt_sha256', 'prediction_sha256'))):
            raise ValueError('Prior v17 origin changed: ' + case)
        check_launch(prior, plan['settings'], plan['source_protocol_sha256'], V17_SHA, case)
        rows[(case, 'v17')] = prior
    return rows


def control_status(result):
    checks, report = result.get('checks') or {}, result.get('report') or {}
    usage = report.get('llm_usage') or {}
    resources = previous.runtime_budget_matches(result, 'offline')
    resources = resources and (result.get('runtime') or {}).get('memory_limit_mb') == previous.SETTINGS['memory_mb']
    llm_absent = usage.get('calls_attempted', usage.get('calls', 0)) == 0
    accepted = all(checks.get(name) is True for name in BASE_CHECKS) and resources and llm_absent
    return {'csv_runtime_contract_passed': accepted, 'runtime_budget_matches': resources,
        'no_llm_calls': llm_absent, 'failed_basic_checks': [name for name in BASE_CHECKS if checks.get(name) is not True],
        'full_refit_complete': (result.get('runtime') or {}).get('submission_provenance', {}).get('full_refit_complete'),
        'modern_evidence_schema_required': False}


def evaluate(args):
    import numpy as np
    import pandas as pd
    plan, new, old = verify(args.protocol)
    records = completed(args.protocol, plan, new, old)
    root = args.protocol.resolve().parent
    if (root / 'comparison.json').exists():
        raise FileExistsError('One-time diagnostic comparison already exists')
    exclusive_json(root / 'evaluation_started.json', {'started_utc': executor.utc(),
        'plan_sha256': executor.digest(args.protocol), 'both_v7_predictions_frozen_before_labels': True,
        'prior_exposure': 'diagnostic labels already revealed in earlier development'})
    rows = []
    for case in CASES:
        info, entry = new['cases'][case], {'case': case, 'versions': {}}
        meta = info['metadata']
        entry['metric'] = meta['metric']
        error = None
        try:
            train = pd.read_csv(Path(info['path']) / 'data/train.csv', dtype={c: str for c in meta['id_columns']})
            with np.load(info['evaluator_path'], allow_pickle=False) as labels:
                truth, expected_ids = labels['y_true'], labels['row_ids'].astype(str)
        except Exception as exc:
            error = type(exc).__name__ + ': ' + str(exc)
        for version in ('v7', 'v17'):
            record = records[(case, version)]
            result, scores, failure = record['result'], {}, error
            if failure is None:
                try:
                    pred, test, _, outputs = executor.prediction_frame(record['prediction_path'], info)
                    if not np.array_equal(test[meta['id_columns'][0]].astype(str), expected_ids):
                        raise ValueError('Evaluator row IDs differ from frozen test order')
                    scores = executor.metric_values(meta, truth, pred[outputs].to_numpy(), train, test)
                except Exception as exc:
                    failure = type(exc).__name__ + ': ' + str(exc)
            status = control_status(result)
            entry['versions'][version] = {**status, 'outer_metrics': scores, 'error': failure,
                'passed': status['csv_runtime_contract_passed'] and failure is None,
                'wall_seconds': result.get('wall_seconds'), 'trials_attempted': result.get('report', {}).get('trials_attempted'),
                'trials_successful': result.get('report', {}).get('trials_successful'),
                'split_hash': result.get('report', {}).get('split_hash'),
                'executor_passed_pre_outer': result.get('passed_pre_outer'),
                'failure_diagnostics': result.get('failure_diagnostics'),
                'origin': 'new_control' if version == 'v7' else 'reused_existing_offline_control',
                **{key: record[key] for key in ('result_sha256', 'receipt_sha256', 'prediction_sha256')}}
        a, b = entry['versions']['v7'], entry['versions']['v17']
        entry['same_inner_split'] = a['split_hash'] is not None and a['split_hash'] == b['split_hash']
        metric = meta['metric']
        if metric in a['outer_metrics'] and metric in b['outer_metrics']:
            sign = -1 if metric == 'rmse' else 1
            entry['v17_vs_v7_utility_gain'] = sign * (b['outer_metrics'][metric] - a['outer_metrics'][metric])
        rows.append(entry)
        executor.write_json(root / 'evaluation_progress.json', {'cases': rows})
    gates = {'both_new_v7_attempts_completed_before_labels': True,
             'all_csv_runtime_contracts_passed': all(v['passed'] for row in rows for v in row['versions'].values()),
             'same_inner_splits': all(row['same_inner_split'] for row in rows)}
    result = {'plan_sha256': executor.digest(args.protocol), 'evaluated_utc': executor.utc(),
        'scope': plan['scope'], 'settings': plan['settings'], 'archive_sha256': {'v7': V7_SHA, 'v17': V17_SHA},
        'cases': rows, 'gates': gates, 'passed': all(gates.values()), 'quality_gain_required': False,
        'platform_score': None, 'limitations': plan['limitations']}
    exclusive_json(root / 'comparison.json', result)
    print(json.dumps({'comparison': str(root / 'comparison.json'), 'gates': gates}))
    return 0 if result['passed'] else 1


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    p = commands.add_parser('freeze')
    p.add_argument('--source-plan', type=Path, default=DEFAULT_SOURCE)
    p.add_argument('--archive', type=Path, default=ROOT / 'submissions/frankenml_solution_v7_flat.zip')
    p.add_argument('--output-root', type=Path, default=DEFAULT_ROOT)
    for name in ('run', 'evaluate', 'validate'):
        p = commands.add_parser(name)
        p.add_argument('--protocol', type=Path, default=DEFAULT_ROOT / 'comparison_plan.json')
    args = parser.parse_args(argv)
    if args.command == 'validate':
        verify(args.protocol)
        print(json.dumps({'valid': True, 'fits_started': False, 'outer_labels_loaded': False}))
        return 0
    return {'freeze': freeze, 'run': run, 'evaluate': evaluate}[args.command](args)


if __name__ == '__main__':
    try:
        raise SystemExit(main())
    except Exception as exc:
        clean = executor.redactor([os.environ.get('OPENAI_API_KEY', '')])
        print(clean(json.dumps({'error': type(exc).__name__, 'message': str(exc)})), file=sys.stderr)
        raise SystemExit(2)
