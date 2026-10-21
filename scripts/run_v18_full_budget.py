#!/usr/bin/env python3
"""Seal and compare six cases, offline versus MiniMax, at the full wall ceiling.

The public comparison_plan.json defines twelve new runs. Its protocol.json is
only compatibility input for the immutable three-mode executor; the legacy
previous_offline slot is unused. Evaluation is one-time and waits for all twelve
completion receipts, including failed runs. Freeze/run never load outer labels.
"""
from __future__ import annotations

import argparse
import copy
import json
import os
from pathlib import Path
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import run_v16_transfer as executor
from run_v16_provider_followup import origin_receipt
import v18_benchmark_adapter as adapter

MODES = ('offline', 'adaptive')
CPUS = {'offline': '0-7', 'adaptive': '8-15'}
MODEL = 'minimax-m3.1-flash-free'
CASE_COUNT = 6
SETTINGS = dict(seconds=10620, trials=72, threads=8, memory_mb=26000,
                seed=20261025, llm_max_calls=12, llm_max_tokens=64000,
                llm_context_chars=18000, policy='portfolio', llm_loop='adaptive',
                llm_features=True)
PURPOSE = 'v18_full_budget_six_case_offline_adaptive_comparison'
DEPENDENCIES = ('scripts/run_v18_full_budget.py', 'scripts/v18_benchmark_adapter.py',
                'scripts/run_v16_provider_followup.py')
COMPATIBILITY = {'unused_mode': 'previous_offline', 'unused_previous_archive_is_same': True,
    'three_mode_executor_completion_claimed': False,
    'explanation': 'Only the two modes in this public plan are executed and evaluated. The immutable legacy executor retains an unused third mode; its evaluate/completed_runs functions must not be called.'}


def case_names(manifest):
    entries = manifest.get('cases')
    if not isinstance(entries, list) or len(entries) != CASE_COUNT:
        raise ValueError('Exactly six preregistered cases are required')
    names = []
    for entry in entries:
        meta = entry['metadata']
        name = meta.get('name')
        if (not isinstance(name, str) or not re.fullmatch(r'[A-Za-z0-9_-]+', name)
                or Path(entry['case_directory']).name != name or name in names):
            raise ValueError('Distinct safe case names must match their directories')
        adapter.validate_metadata(meta)
        names.append(name)
    return names


def schedule(cases):
    return [{'case': case, 'mode': mode, 'cpus': CPUS[mode]} for case in cases for mode in MODES]


def freeze(args):
    manifest_path, archive = args.manifest.resolve(), args.archive.resolve()
    names = case_names(executor.read_json(manifest_path))
    provider = executor.provider_identity(require_key=True)
    if provider['model'] != MODEL or provider['provider_headers'] != 'opencode_go':
        raise ValueError('This experiment requires MiniMax through OpenCode Go')
    output = args.output_root.resolve()
    reserved = ('protocol.json', 'comparison_plan.json', 'runs', 'evaluation_started.json',
                'comparison.json', 'suite_started.json', 'suite_finished.json')
    if any((output / name).exists() for name in reserved):
        raise FileExistsError('Use a new run root; partial and completed attempts are immutable')
    numeric = {k: v for k, v in SETTINGS.items() if k not in {'policy', 'llm_loop', 'llm_features'}}
    executor.freeze(argparse.Namespace(manifest=manifest_path, archive=archive,
        previous_archive=archive, case=None, output_root=output, **numeric))
    execution_path = output / 'protocol.json'
    execution = executor.verify_protocol(execution_path)
    plan = {'schema_version': 1, 'purpose': PURPOSE, 'created_utc': executor.utc(),
        'executor_protocol': str(execution_path), 'executor_protocol_sha256': executor.digest(execution_path),
        'dependency_sha256': {name: executor.digest(ROOT / name) for name in DEPENDENCIES},
        'manifest': str(manifest_path), 'manifest_sha256': executor.digest(manifest_path),
        'archive_sha256': execution['archive_sha256'], 'provider': provider,
        'settings': copy.deepcopy(SETTINGS), 'cases': names, 'modes': list(MODES),
        'schedule': schedule(names), 'expected_runs': CASE_COUNT * len(MODES),
        'run_order': 'Manifest order; run the offline/adaptive pair concurrently, wait for both exits, then start the next case.',
        'old_results_reused': False, 'source_changes_allowed': False,
        'executor_compatibility': copy.deepcopy(COMPATIBILITY),
        **{key: execution[key] for key in ('evaluation_scope', 'case_evaluation_scope', 'selection_rule')},
        'outer_label_policy': 'All twelve exact completion, prediction and adapter-origin receipts must verify before any evaluator labels are loaded; failed completed runs remain included. Evaluation is one-time.',
        'quality_gain_required': False, 'independent_references': False,
        'limitations': [
            'Six cases and one fixed seed; this comparison does not establish SOTA, Kaggle Grandmaster ability, statistical significance or a Boosters score.',
            'Previously exposed original cases remain development diagnostics. Additional cases retain their declared preparation/split provenance; public source data may have appeared in LLM pretraining.',
            'The control is the same v18 archive without LLM. This harness trains no independent strong reference, and observed mode differences do not isolate an individual feature or reasoning step.',
            'Both modes receive equal wall, search, CPU and RAM limits. API waiting, retries and secondary research fits consume the adaptive wall budget.',
            '10620 seconds and 72 primary trials are ceilings, not mandatory consumption; an early stop is recorded with actual usage and stopping evidence.',
            'The 64000 observed output-token cap gates new API requests; an in-flight response may exceed it and timeout usage can be unknown.',
            'ARI is an external clustering evaluation only; clustering selects models with its declared unsupervised inner criterion, without external labels.',
            'No outer metric or quality gain is required for technical success; failures and all compared scores are retained without selecting new seeds, datasets or recipes.'],
        'credentials_saved': False}
    executor.write_json(output / 'comparison_plan.json', plan)
    print(json.dumps({'plan': str(output / 'comparison_plan.json'), 'expected_runs': 12,
                      'cases': names, 'settings': SETTINGS, 'archive_sha256': plan['archive_sha256']}))
    return 0


def verify(path):
    path = Path(path).resolve()
    plan = executor.read_json(path)
    names = case_names(executor.read_json(Path(plan['manifest'])))
    if (plan.get('purpose') != PURPOSE or plan.get('schema_version') != 1
            or plan.get('modes') != list(MODES) or plan.get('cases') != names
            or plan.get('schedule') != schedule(names) or plan.get('expected_runs') != 12
            or plan.get('settings') != SETTINGS or plan.get('old_results_reused') is not False
            or plan.get('source_changes_allowed') is not False
            or plan.get('executor_compatibility') != COMPATIBILITY
            or set(plan.get('dependency_sha256', {})) != set(DEPENDENCIES)):
        raise ValueError('Plan differs from the declared twelve-run contract')
    execution_path = Path(plan['executor_protocol'])
    if execution_path != path.parent / 'protocol.json':
        raise ValueError('Executor protocol must belong to this comparison root')
    sealed = [(execution_path, plan['executor_protocol_sha256']),
              (Path(plan['manifest']), plan['manifest_sha256'])]
    sealed += [(ROOT / name, value) for name, value in plan['dependency_sha256'].items()]
    for filename, expected in sealed:
        if executor.digest(filename) != expected:
            raise ValueError('Frozen comparison dependency changed: ' + str(filename))
    execution = executor.verify_protocol(execution_path)
    if (execution['settings'] != SETTINGS or set(execution['cases']) != set(names)
            or execution['archive_sha256'] != plan['archive_sha256']
            or execution['previous_archive_sha256'] != plan['archive_sha256']
            or execution['manifest'] != plan['manifest']
            or execution['manifest_sha256'] != plan['manifest_sha256']
            or execution['provider'] != plan['provider']
            or execution['provider']['model'] != MODEL
            or execution['provider']['provider_headers'] != 'opencode_go'
            or any(execution[key] != plan[key] for key in
                   ('evaluation_scope', 'case_evaluation_scope', 'selection_rule'))):
        raise ValueError('Executor source, case, provider or settings differ from the public plan')
    return plan, execution


def harness_origin(plan_path, plan, row, case, mode):
    """Bind immutable executor artifacts to the adapter actually used by v18."""
    return {'schema_version': 1, 'completed': True, 'outer_labels_opened': False,
        'case': case, 'mode': mode, 'plan_sha256': executor.digest(plan_path),
        'executor_protocol_sha256': plan['executor_protocol_sha256'],
        'dependency_sha256': plan['dependency_sha256'],
        'archive_sha256': plan['archive_sha256'],
        **{key: row[key] for key in ('result_sha256', 'receipt_sha256', 'prediction_sha256')}}


def run(args):
    plan, execution = verify(args.protocol)
    if args.case not in plan['cases'] or args.mode not in MODES or args.cpus != CPUS[args.mode]:
        raise ValueError('Run must match a declared case, mode and CPU partition')
    if args.mode == 'adaptive' and executor.provider_identity(require_key=True) != plan['provider']:
        raise ValueError('Provider identity differs from the frozen plan')
    original_prediction, original_audit = executor.prediction_frame, executor.audit_research
    try:
        # Process-local adapter binding only; old executor files stay untouched.
        executor.prediction_frame, executor.audit_research = adapter.prediction_frame, adapter.audit_research
        code = executor.run(argparse.Namespace(protocol=Path(plan['executor_protocol']),
                                               case=args.case, mode=args.mode, cpus=args.cpus))
    finally:
        executor.prediction_frame, executor.audit_research = original_prediction, original_audit
    row = origin_receipt(plan['executor_protocol'], execution, args.case, args.mode)
    receipt = harness_origin(args.protocol, plan, row, args.case, args.mode)
    destination = Path(row['result_path']).parent / 'harness_receipt.json'
    with destination.open('x') as handle:
        json.dump(receipt, handle, indent=2, sort_keys=True)
        handle.write('\n')
    return code


def completed(path, plan, execution):
    """Require all 12 origins before the caller may load any outer answers."""
    records = {}
    for item in schedule(plan['cases']):
        case, mode = item['case'], item['mode']
        row = origin_receipt(plan['executor_protocol'], execution, case, mode)
        directory = Path(row['result_path']).parent
        launch = executor.read_json(directory / 'launch.json')
        if (launch.get('settings') != SETTINGS or launch.get('cpus') != item['cpus']
                or launch.get('protocol_sha256') != plan['executor_protocol_sha256']
                or launch.get('archive_sha256') != plan['archive_sha256']
                or launch.get('case') != case or launch.get('mode') != mode):
            raise ValueError('Launch differs from the frozen schedule: ' + mode + '/' + case)
        expected = harness_origin(path, plan, row, case, mode)
        saved = executor.read_json(directory / 'harness_receipt.json')
        if (saved != expected or saved.get('completed') is not True
                or saved.get('outer_labels_opened') is not False):
            raise ValueError('Missing or changed v18 adapter origin: ' + mode + '/' + case)
        row['harness_receipt_sha256'] = executor.digest(directory / 'harness_receipt.json')
        records[(case, mode)] = row
    return records


def runtime_budget_matches(result, mode):
    runtime = result.get('runtime') or {}
    usage = (result.get('report') or {}).get('llm_usage') or {}
    start, end = (int(v) for v in CPUS[mode].split('-'))
    return (runtime.get('budget_seconds') == SETTINGS['seconds']
            and runtime.get('threads') == SETTINGS['threads']
            and runtime.get('memory_limit_mb') == SETTINGS['memory_mb']
            and runtime.get('affinity_cpus') == list(range(start, end + 1))
            and usage.get('max_calls') == SETTINGS['llm_max_calls']
            and usage.get('max_output_tokens') == SETTINGS['llm_max_tokens'])


def activity(result):
    report, runtime = result.get('report') or {}, result.get('runtime') or {}
    usage = report.get('llm_usage') or {}
    return {'wall_seconds': result.get('wall_seconds'),
        'unused_wall_seconds': max(0., SETTINGS['seconds'] - result.get('wall_seconds', SETTINGS['seconds'])),
        'actual_wall_budget_seconds': runtime.get('budget_seconds'), 'actual_threads': runtime.get('threads'),
        'actual_memory_limit_mb': runtime.get('memory_limit_mb'), 'actual_affinity_cpus': runtime.get('affinity_cpus'),
        'trials_attempted': report.get('trials_attempted'), 'trials_successful': report.get('trials_successful'),
        'refits_successful': report.get('refits_successful'), 'api_attempts': usage.get('calls_attempted'),
        'valid_api_responses': usage.get('successful_calls'), 'api_wall_seconds': usage.get('wall_seconds'),
        'observed_completion_tokens': usage.get('completion_tokens_observed'),
        'output_budget_charged': usage.get('output_budget_charged'),
        'runtime_status': runtime.get('status'), 'search_expansion': report.get('search_expansion'),
        'research_action_count': result.get('research_action_count', 0),
        'secondary_fit_count': result.get('research_audit', {}).get('secondary_fit_count', 0),
        'stopping_reason_note': 'Use saved engine events and budget counters; elapsed time alone does not identify the stopping reason.'}


def evaluate(args):
    import numpy as np
    import pandas as pd
    plan, execution = verify(args.protocol)
    records = completed(args.protocol, plan, execution)
    root = args.protocol.resolve().parent
    if (root / 'comparison.json').exists():
        raise FileExistsError('Comparison is immutable')
    with (root / 'evaluation_started.json').open('x') as lock:
        json.dump({'started_utc': executor.utc(), 'plan_sha256': executor.digest(args.protocol),
                   'all_twelve_completed_before_labels': True}, lock)
    rows = []
    for case in plan['cases']:
        info = execution['cases'][case]
        meta = info['metadata']
        entry = {'case': case, 'task_type': meta['task_type'], 'metric': meta['metric'], 'modes': {},
                 'evaluation_scope': plan['case_evaluation_scope'][case]}
        case_error = None
        try:
            train = pd.read_csv(Path(info['path']) / 'data/train.csv', dtype={c: str for c in meta['id_columns']})
            with np.load(info['evaluator_path'], allow_pickle=False) as labels:
                truth, expected_ids = labels['y_true'], labels['row_ids'].astype(str)
        except Exception as exc:
            case_error = type(exc).__name__ + ': ' + str(exc)
        for mode in MODES:
            record, error, scores = records[(case, mode)], case_error, {}
            result = record['result']
            if error is None:
                try:
                    pred, test, sample, outputs = adapter.prediction_frame(record['prediction_path'], info)
                    if not np.array_equal(test[meta['id_columns'][0]].astype(str), expected_ids):
                        raise ValueError('Evaluator IDs differ from frozen test order')
                    scores = adapter.metric_values(meta, truth, pred[outputs].to_numpy(), train, test)
                except Exception as exc:
                    error = type(exc).__name__ + ': ' + str(exc)
            entry['modes'][mode] = {'outer_metrics': scores, 'error': error,
                'passed': result['passed_pre_outer'] is True and error is None and runtime_budget_matches(result, mode),
                'passed_pre_outer': result['passed_pre_outer'], 'activity': activity(result),
                'runtime_budget_matches_plan': runtime_budget_matches(result, mode),
                'llm_audit': result.get('llm_audit'), 'research_audit': result.get('research_audit'),
                'failure_diagnostics': result.get('failure_diagnostics'),
                'split_hash': result.get('report', {}).get('split_hash'),
                'selection_metric': result.get('report', {}).get('selection_metric'),
                **{key: record[key] for key in ('result_sha256', 'receipt_sha256', 'prediction_sha256', 'harness_receipt_sha256')}}
            executor.write_json(root / 'evaluation_progress.json', {'completed_cases': rows, 'current_case': entry})
        off, on = (entry['modes'][m] for m in MODES)
        entry['same_inner_split'] = off['split_hash'] is not None and off['split_hash'] == on['split_hash']
        metric = meta['metric']
        if all(metric in row['outer_metrics'] for row in (off, on)):
            a, b = on['outer_metrics'][metric], off['outer_metrics'][metric]
            sign = -1 if metric == 'rmse' else 1
            entry['adaptive_vs_offline_utility_gain'] = sign * (a - b)
            entry['adaptive_vs_offline_relative_gain'] = sign * (a - b) / abs(b) if b else None
        rows.append(entry)
        executor.write_json(root / 'evaluation_progress.json', {'completed_cases': rows})
    gates = {'all_twelve_completed_before_labels': True,
        'all_runs_valid': all(mode['passed'] for row in rows for mode in row['modes'].values()),
        'same_inner_splits': all(row['same_inner_split'] for row in rows)}
    result = {'plan_sha256': executor.digest(args.protocol), 'evaluated_utc': executor.utc(),
        'archive_sha256': plan['archive_sha256'], 'provider': plan['provider'], 'settings': SETTINGS,
        'cases': rows, 'gates': gates, 'passed': all(gates.values()), 'quality_gain_required': False,
        'old_results_reused': False, 'legacy_three_mode_completion_claimed': False,
        'independent_references': False, 'evaluation_scope': plan['evaluation_scope'],
        'selection_rule': plan['selection_rule'], 'limitations': plan['limitations']}
    executor.write_json(root / 'comparison.json', result)
    print(json.dumps({'comparison': str(root / 'comparison.json'), 'gates': gates, 'passed': result['passed']}))
    return 0 if result['passed'] else 1


def suite(args):
    """Execute pairs in manifest order; no scoring, no silent retry or overwrite."""
    plan, _ = verify(args.protocol)
    root = args.protocol.resolve().parent
    with (root / 'suite_started.json').open('x') as lock:
        json.dump({'started_utc': executor.utc(), 'plan_sha256': executor.digest(args.protocol)}, lock)
    outcomes = []
    for case in plan['cases']:
        running = []
        for mode in MODES:
            log = (root / ('driver_' + case + '_' + mode + '.log')).open('x')
            command = [sys.executable, str(Path(__file__).resolve()), 'run', '--protocol',
                       str(args.protocol.resolve()), '--case', case, '--mode', mode, '--cpus', CPUS[mode]]
            try:
                process = subprocess.Popen(command, env=os.environ.copy(), stdout=log, stderr=subprocess.STDOUT)
                running.append((mode, process, log))
            except OSError as exc:
                log.close()
                outcomes.append({'case': case, 'mode': mode, 'returncode': 2,
                                 'launch_error': type(exc).__name__, 'finished_utc': executor.utc()})
        for mode, process, log in running:
            # The immutable worker enforces seconds+45 and kills its process group.
            code = process.wait()
            log.close()
            outcomes.append({'case': case, 'mode': mode, 'returncode': code, 'finished_utc': executor.utc()})
            executor.write_json(root / 'suite_progress.json', {'completed': outcomes, 'outer_labels_opened': False})
        print(json.dumps({'case_pair_completed': case, 'outcomes': outcomes[-2:]}), flush=True)
    executor.write_json(root / 'suite_finished.json', {'completed': outcomes, 'outer_labels_opened': False})
    return 0 if all(row['returncode'] == 0 for row in outcomes) else 1


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    command = sub.add_parser('freeze')
    command.add_argument('--manifest', type=Path, required=True)
    command.add_argument('--archive', type=Path, required=True)
    command.add_argument('--output-root', type=Path, required=True)
    for name in ('run', 'suite', 'evaluate', 'validate'):
        command = sub.add_parser(name)
        command.add_argument('--protocol', type=Path, required=True)
        if name == 'run':
            command.add_argument('--case', required=True)
            command.add_argument('--mode', choices=MODES, required=True)
            command.add_argument('--cpus', required=True)
    args = parser.parse_args(argv)
    if args.command == 'validate':
        plan, _ = verify(args.protocol)
        print(json.dumps({'valid': True, 'cases': plan['cases'], 'expected_runs': 12, 'outer_labels_opened': False}))
        return 0
    return {'freeze': freeze, 'run': run, 'suite': suite, 'evaluate': evaluate}[args.command](args)


if __name__ == '__main__':
    try:
        raise SystemExit(main())
    except Exception as exc:
        clean = executor.redactor([os.environ.get('OPENAI_API_KEY', '')])
        print(clean(json.dumps({'error': type(exc).__name__, 'message': str(exc)})), file=sys.stderr)
        raise SystemExit(2)
