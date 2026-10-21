#!/usr/bin/env python3
"""Frozen four-run, full-budget v17 comparison using the unchanged executor.

comparison_plan.json defines the experiment. protocol.json is compatibility
input for the older three-mode executor; its previous_offline slot is unused.
No old result is reused and no outer labels are opened until all four finish.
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

MODES = ('offline', 'adaptive')
CASES = ('original_regression', 'original_classification_shift')
CPUS = {'offline': '0-7', 'adaptive': '8-15'}
ARCHIVE_SHA = '969dc9d68767cdb3f7f5eda2a69f431b7facfd7aaf1fce8adea7e501b0e66210'
MODEL = 'minimax-m3.1-flash-free'
SETTINGS = dict(seconds=10620, trials=72, threads=8, memory_mb=26000,
                seed=20261025, llm_max_calls=12, llm_max_tokens=64000,
                llm_context_chars=18000, policy='portfolio', llm_loop='adaptive',
                llm_features=True)
PURPOSE = 'v17_full_budget_offline_adaptive_four_run_comparison'
ORIGIN_HELPER = ROOT / 'scripts/run_v16_provider_followup.py'


def schedule():
    return [{'case': case, 'mode': mode, 'cpus': CPUS[mode]}
            for case in CASES for mode in MODES]


def freeze(args):
    source_path = args.source_protocol.resolve()
    source = executor.verify_protocol(source_path)
    if set(source['cases']) != set(CASES) or source['archive_sha256'] != ARCHIVE_SHA:
        raise ValueError('Expected the delivered v17 archive and both original diagnostic cases')
    provider = executor.provider_identity(require_key=True)
    if provider['model'] != MODEL or provider['provider_headers'] != 'opencode_go':
        raise ValueError('This experiment requires the requested MiniMax model through OpenCode Go')
    output = args.output_root.resolve()
    if output.exists():
        raise FileExistsError('Use a new output root; completed or partial attempts are never overwritten')
    numeric = {k: v for k, v in SETTINGS.items() if k not in {'policy', 'llm_loop', 'llm_features'}}
    executor.freeze(argparse.Namespace(manifest=Path(source['manifest']),
        archive=Path(source['archive']), previous_archive=Path(source['archive']),
        case=[Path(source['cases'][c]['path']) for c in CASES], output_root=output, **numeric))
    execution_path = output / 'protocol.json'
    execution = executor.verify_protocol(execution_path)
    plan = {'schema_version': 1, 'purpose': PURPOSE, 'created_utc': executor.utc(),
        'source_protocol': str(source_path), 'source_protocol_sha256': executor.digest(source_path),
        'executor_protocol': str(execution_path), 'executor_protocol_sha256': executor.digest(execution_path),
        'runner_sha256': executor.digest(__file__), 'origin_helper_sha256': executor.digest(ORIGIN_HELPER),
        'archive_sha256': ARCHIVE_SHA, 'provider': provider, 'settings': copy.deepcopy(SETTINGS),
        'cases': list(CASES), 'modes': list(MODES), 'schedule': schedule(),
        'run_order': 'regression pair then classification pair; each pair completes before the next starts',
        'expected_runs': 4, 'old_results_reused': False, 'source_changes_allowed': False,
        'executor_compatibility': {
            'unused_mode': 'previous_offline', 'unused_previous_archive_is_same_v17': True,
            'three_mode_executor_completion_claimed': False,
            'explanation': 'The unchanged executor retains legacy three-mode metadata. This plan alone defines the four required runs; its unused previous_offline slot is never run or presented as a control. Legacy evaluator/completed_runs must not be called.'},
        'evaluation_scope': execution['evaluation_scope'],
        'case_evaluation_scope': execution['case_evaluation_scope'],
        'outer_label_policy': 'All four exact result/receipt/prediction identities must be frozen before a single evaluator label is loaded. Evaluation is one-time; failures are retained.',
        'quality_gain_required': False,
        'limitations': [
            'Previously exposed original-task diagnostic splits, one seed; not a fresh holdout, SOTA comparison or Boosters score.',
            'Both modes receive the same full wall, CPU, RAM and search budgets. API waiting, retries and research fits consume the adaptive wall budget.',
            '10620 seconds is a ceiling. The unchanged v17 may finish earlier because search, iteration or LLM budgets are exhausted. This experiment does not force idle waiting or modify the agent to spend the full time.',
            'The 64000 observed output-token cap is soft: it gates new API requests and does not truncate an in-flight answer; timeout usage can be unknown.',
            'Differences estimate the complete adaptive mode on this diagnostic split. They do not identify a causal effect of any single feature or establish generally superior reasoning.',
            'The 900-second results remain separate; current results do not select a new archive, seed, recipe or hyperparameters.'],
        'credentials_saved': False}
    executor.write_json(output / 'comparison_plan.json', plan)
    print(json.dumps({'plan': str(output / 'comparison_plan.json'), 'expected_runs': 4,
                      'settings': SETTINGS, 'archive_sha256': ARCHIVE_SHA}))
    return 0


def verify(path):
    path = Path(path).resolve()
    plan = executor.read_json(path)
    if (plan.get('purpose') != PURPOSE or plan.get('schema_version') != 1
            or plan.get('modes') != list(MODES) or plan.get('cases') != list(CASES)
            or plan.get('schedule') != schedule() or plan.get('expected_runs') != 4
            or plan.get('settings') != SETTINGS or plan.get('archive_sha256') != ARCHIVE_SHA
            or plan.get('old_results_reused') is not False
            or plan.get('source_changes_allowed') is not False):
        raise ValueError('Full-budget comparison plan differs from the declared four runs')
    execution_path = Path(plan['executor_protocol'])
    if execution_path != path.parent / 'protocol.json':
        raise ValueError('Executor protocol must belong to this comparison root')
    for filename, expected in ((execution_path, plan['executor_protocol_sha256']),
                               (Path(plan['source_protocol']), plan['source_protocol_sha256']),
                               (Path(__file__), plan['runner_sha256']),
                               (ORIGIN_HELPER, plan['origin_helper_sha256'])):
        if executor.digest(filename) != expected:
            raise ValueError('Frozen comparison dependency changed: ' + str(filename))
    execution = executor.verify_protocol(execution_path)
    if (execution['settings'] != SETTINGS or set(execution['cases']) != set(CASES)
            or execution['archive_sha256'] != ARCHIVE_SHA
            or execution['previous_archive_sha256'] != ARCHIVE_SHA
            or execution['provider'] != plan['provider']
            or execution['provider']['model'] != MODEL
            or execution['provider']['provider_headers'] != 'opencode_go'
            or execution['evaluation_scope'] != plan['evaluation_scope']
            or execution['case_evaluation_scope'] != plan['case_evaluation_scope']):
        raise ValueError('Executor identity/settings differ from the full-budget plan')
    compatibility = plan.get('executor_compatibility', {})
    if (compatibility.get('unused_mode') != 'previous_offline'
            or compatibility.get('unused_previous_archive_is_same_v17') is not True
            or compatibility.get('three_mode_executor_completion_claimed') is not False):
        raise ValueError('Unused legacy mode must not be claimed as an executed control')
    return plan, execution


def run(args):
    plan, execution = verify(args.protocol)
    if args.case not in CASES or args.mode not in MODES or args.cpus != CPUS[args.mode]:
        raise ValueError('Run must match a declared case, mode and CPU partition')
    return executor.run(argparse.Namespace(protocol=Path(plan['executor_protocol']),
                                           case=args.case, mode=args.mode, cpus=args.cpus))


def completed(path, plan, execution):
    records = {}
    for item in schedule():
        case, mode = item['case'], item['mode']
        row = origin_receipt(plan['executor_protocol'], execution, case, mode)
        launch = executor.read_json(Path(row['result_path']).parent / 'launch.json')
        if (launch.get('settings') != SETTINGS or launch.get('cpus') != item['cpus']
                or launch.get('protocol_sha256') != plan['executor_protocol_sha256']
                or launch.get('archive_sha256') != ARCHIVE_SHA
                or launch.get('case') != case or launch.get('mode') != mode):
            raise ValueError('Launch identity differs from the frozen schedule: ' + mode + '/' + case)
        records[(case, mode)] = row
    return records


def activity(result):
    report = result.get('report') or {}
    usage = report.get('llm_usage') or {}
    runtime = result.get('runtime') or {}
    return {'wall_seconds': result['wall_seconds'],
            'unused_wall_seconds': max(0., SETTINGS['seconds'] - result['wall_seconds']),
            'actual_wall_budget_seconds': runtime.get('budget_seconds'),
            'actual_threads': runtime.get('threads'),
            'actual_memory_limit_mb': runtime.get('memory_limit_mb'),
            'actual_affinity_cpus': runtime.get('affinity_cpus'),
            'trials_attempted': report.get('trials_attempted'),
            'trials_successful': report.get('trials_successful'),
            'refits_successful': report.get('refits_successful'),
            'api_attempts': usage.get('calls_attempted'),
            'valid_api_responses': usage.get('successful_calls'),
            'api_wall_seconds': usage.get('wall_seconds'),
            'observed_completion_tokens': usage.get('completion_tokens_observed'),
            'output_budget_charged': usage.get('output_budget_charged'),
            'runtime_status': runtime.get('status'),
            'search_status_note': 'An early finish is not itself proof of a particular stopping reason; consult saved events, trial indices and LLM usage.',
            'research_action_count': result.get('research_action_count', 0),
            'secondary_fit_count': result.get('research_audit', {}).get('secondary_fit_count', 0)}


def runtime_budget_matches(result, mode):
    runtime = result.get('runtime') or {}
    usage = (result.get('report') or {}).get('llm_usage') or {}
    start, end = (int(v) for v in CPUS[mode].split('-'))
    return (runtime.get('budget_seconds') == SETTINGS['seconds']
            and runtime.get('threads') == SETTINGS['threads']
            and runtime.get('affinity_cpus') == list(range(start, end + 1))
            and usage.get('max_calls') == SETTINGS['llm_max_calls']
            and usage.get('max_output_tokens') == SETTINGS['llm_max_tokens'])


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
                   'all_four_completed_before_labels': True}, lock)
    rows = []
    for case in CASES:
        info = execution['cases'][case]
        meta = info['metadata']
        entry = {'case': case, 'metric': meta['metric'], 'modes': {},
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
                    pred, test, sample, outputs = executor.prediction_frame(record['prediction_path'], info)
                    if not np.array_equal(test[meta['id_columns'][0]].astype(str), expected_ids):
                        raise ValueError('Evaluator IDs differ from frozen test order')
                    scores = executor.metric_values(meta, truth, pred[outputs].to_numpy(), train, test)
                except Exception as exc:
                    error = type(exc).__name__ + ': ' + str(exc)
            entry['modes'][mode] = {'outer_metrics': scores, 'error': error,
                'passed': result['passed_pre_outer'] is True and error is None and runtime_budget_matches(result, mode),
                'passed_pre_outer': result['passed_pre_outer'], 'activity': activity(result),
                'runtime_budget_matches_plan': runtime_budget_matches(result, mode),
                'llm_audit': result.get('llm_audit'), 'research_audit': result.get('research_audit'),
                'failure_diagnostics': result.get('failure_diagnostics'),
                'split_hash': result.get('report', {}).get('split_hash'),
                'result_sha256': record['result_sha256'], 'receipt_sha256': record['receipt_sha256'],
                'prediction_sha256': record['prediction_sha256']}
        off, on = (entry['modes'][m] for m in MODES)
        entry['same_inner_split'] = off['split_hash'] is not None and off['split_hash'] == on['split_hash']
        metric = meta['metric']
        if all(metric in r['outer_metrics'] for r in (off, on)):
            a, b = on['outer_metrics'][metric], off['outer_metrics'][metric]
            sign = -1 if metric == 'rmse' else 1
            entry['adaptive_vs_offline_utility_gain'] = sign * (a - b)
            entry['adaptive_vs_offline_relative_gain'] = sign * (a - b) / abs(b) if b else None
        rows.append(entry)
        executor.write_json(root / 'evaluation_progress.json', {'completed_cases': rows})
    gates = {'all_four_completed_before_labels': True,
             'all_runs_valid': all(m['passed'] for r in rows for m in r['modes'].values()),
             'same_inner_splits': all(r['same_inner_split'] for r in rows)}
    result = {'plan_sha256': executor.digest(args.protocol), 'evaluated_utc': executor.utc(),
        'archive_sha256': ARCHIVE_SHA, 'provider': plan['provider'], 'settings': SETTINGS,
        'cases': rows, 'gates': gates, 'passed': all(gates.values()), 'quality_gain_required': False,
        'old_results_reused': False, 'legacy_three_mode_completion_claimed': False,
        'evaluation_scope': plan['evaluation_scope'], 'limitations': plan['limitations']}
    executor.write_json(root / 'comparison.json', result)
    print(json.dumps({'comparison': str(root / 'comparison.json'), 'gates': gates, 'passed': result['passed']}))
    return 0 if result['passed'] else 1


def suite(args):
    """Run fixed pairs without ever opening labels; preserves failed attempts."""
    plan, _ = verify(args.protocol)
    root = args.protocol.resolve().parent
    with (root / 'suite_started.json').open('x') as lock:
        json.dump({'started_utc': executor.utc(), 'plan_sha256': executor.digest(args.protocol)}, lock)
    outcomes = []
    for case in CASES:
        running = []
        for mode in MODES:
            log = (root / ('driver_' + case + '_' + mode + '.log')).open('x')
            command = [sys.executable, str(Path(__file__).resolve()), 'run', '--protocol',
                       str(args.protocol.resolve()), '--case', case, '--mode', mode, '--cpus', CPUS[mode]]
            process = subprocess.Popen(command, env=os.environ.copy(), stdout=log, stderr=subprocess.STDOUT)
            running.append((mode, process, log))
        for mode, process, log in running:
            code = process.wait()
            log.close()
            outcomes.append({'case': case, 'mode': mode, 'returncode': code, 'finished_utc': executor.utc()})
            executor.write_json(root / 'suite_progress.json', {'completed': outcomes, 'outer_labels_opened': False})
        print(json.dumps({'case_pair_completed': case, 'outcomes': outcomes[-2:]}), flush=True)
    executor.write_json(root / 'suite_finished.json', {'completed': outcomes, 'outer_labels_opened': False})
    return 0 if all(r['returncode'] == 0 for r in outcomes) else 1


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    p = sub.add_parser('freeze')
    p.add_argument('--source-protocol', type=Path, required=True)
    p.add_argument('--output-root', type=Path, required=True)
    for command in ('run', 'suite', 'evaluate', 'validate'):
        p = sub.add_parser(command)
        p.add_argument('--protocol', type=Path, required=True)
        if command == 'run':
            p.add_argument('--case', required=True)
            p.add_argument('--mode', choices=MODES, required=True)
            p.add_argument('--cpus', required=True)
    args = parser.parse_args(argv)
    if args.command == 'validate':
        verify(args.protocol)
        print(json.dumps({'valid': True, 'outer_labels_opened': False}))
        return 0
    return {'freeze': freeze, 'run': run, 'suite': suite, 'evaluate': evaluate}[args.command](args)


if __name__ == '__main__':
    try:
        raise SystemExit(main())
    except Exception as exc:
        clean = executor.redactor([os.environ.get('OPENAI_API_KEY', '')])
        print(clean(json.dumps({'error': type(exc).__name__, 'message': str(exc)})), file=sys.stderr)
        raise SystemExit(2)
