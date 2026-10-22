#!/usr/bin/env python3
"""Frozen toolkit off/on comparison: eight live-LLM runs and two fixed references.

Freeze and run never deserialize evaluator labels. The immutable v16 executor
is called in adaptive mode in two separate roots. A process-local subprocess
proxy supplies the one environment flag its legacy environment builder omits.
The public plan, not the executor's unused offline slots, defines this suite.
"""
from __future__ import annotations

import argparse
import copy
import importlib
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import run_v16_transfer as executor
from run_v16_provider_followup import origin_receipt
import run_v19_references as references
import v18_benchmark_adapter as metrics

ARMS = ('toolkit_off', 'toolkit_on')
ENABLED = {'toolkit_off': False, 'toolkit_on': True}
CPUS = {'toolkit_off': '0-7', 'toolkit_on': '8-15'}
ORIGINAL = ('original_regression', 'original_classification_shift')
FRESH = ('appliances_energy', 'pricerunner_text')
CASES = ORIGINAL + FRESH
REFERENCE_CPUS = dict(zip(FRESH, ('0-7', '8-15')))
MODEL = 'minimax-m3.1-flash-free'
SETTINGS = dict(seconds=10620, trials=72, threads=8, memory_mb=26000,
                seed=20261025, llm_max_calls=12, llm_max_tokens=64000,
                llm_context_chars=18000, policy='portfolio', llm_loop='adaptive', llm_features=True)
REFERENCE_SETTINGS = dict(seconds=600, threads=8, memory_mb=26000)
PURPOSE = 'v19_same_source_live_llm_toolkit_off_on_with_fixed_references'
DEPENDENCIES = ('scripts/run_v19_toolkit_comparison.py', 'scripts/run_v19_references.py',
    'scripts/v19_benchmark_adapter.py', 'scripts/v18_benchmark_adapter.py',
    'scripts/run_v16_provider_followup.py')
COMPATIBILITY = {'executed_mode': 'adaptive', 'unused_modes': ['previous_offline', 'offline'],
    'unused_previous_archive_is_same': True, 'legacy_three_mode_completion_claimed': False}
LIMITATIONS = [
    'Two previously exposed original development diagnostics and two new fixed transfer cases; no SOTA, Kaggle Grandmaster, statistical significance or Boosters score claim.',
    'Both arms use the same source and live MiniMax with equal ceilings. Only FRANKEN_LLM_TOOLKIT differs in the controlled child environment; distinct equal-sized CPU partitions are declared.',
    'A toolkit comparison bundles data inspection, evidence retention and fitted transforms. It does not isolate causal contribution of each tool or of selected LLM ancestry.',
    'The independent fixed references receive 600 seconds versus 10620 seconds per agent, with eight CPU threads each. This is an explicitly unequal compute comparison, not an optimized published SOTA reproduction.',
    'Public source data may have appeared in LLM pretraining. One seed and one fixed outer partition per case are used without retries or outcome-driven recipe changes.',
    'Wall, trial and API settings are ceilings; actual usage, failed attempts, incomplete refits and tool activity remain visible. Additional LLM/code/research fits can exceed the primary-iteration count.',
    'The aggregate observed output-token cap gates subsequent calls, not an in-flight response; usage of timed-out responses can be unknown.',
    'Technical completion and schema/provenance validity do not require a quality gain. All results, including failed runs, are retained. No evaluation occurs before all ten completion receipts verify.']


def write_new(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x') as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write('\n')


def safe_error(exc):
    clean = executor.redactor([os.environ.get('OPENAI_API_KEY', '')])
    return clean(type(exc).__name__ + ': ' + str(exc))[:2000]


def adapter():
    return importlib.import_module('v19_benchmark_adapter')


def combined_manifest(original_path, fresh_path):
    original_path, fresh_path = Path(original_path), Path(fresh_path)
    old, new = (executor.read_json(p) for p in (original_path, fresh_path))
    if [e['metadata']['name'] for e in old['cases']] != list(ORIGINAL):
        raise ValueError('Expected the two original exposed diagnostic cases in fixed order')
    if [e['metadata']['name'] for e in new['cases']] != list(FRESH):
        raise ValueError('Expected the two sealed V19 transfer cases in fixed order')
    entries = copy.deepcopy(old['cases'] + new['cases'])
    for entry in entries:
        meta = entry['metadata']
        metrics.validate_metadata(meta)
        if meta['metric'] not in ('rmse', 'macro_f1') or Path(entry['case_directory']).name != meta['name']:
            raise ValueError('Case name or declared metric differs from the comparison contract')
        if meta['name'] in ORIGINAL and meta.get('audit_labels_previously_revealed') is not True:
            raise ValueError('Original partitions must remain explicitly previously exposed')
        if meta['name'] in FRESH and meta.get('audit_labels_previously_revealed') is True:
            raise ValueError('Fresh task labels have already been exposed')
    return {'version': 'v19_four_case_fixed_toolkit_comparison',
        'source_manifests': {str(Path(p).resolve()): executor.digest(p) for p in (original_path, fresh_path)},
        'cases': entries}


def schedule():
    return ([{'kind': 'agent', 'case': case, 'arm': arm, 'cpus': CPUS[arm]}
             for case in CASES for arm in ARMS] +
            [{'kind': 'reference', 'case': case, 'cpus': REFERENCE_CPUS[case]} for case in FRESH])


def freeze(args):
    output, archive = args.output_root.resolve(), args.archive.resolve()
    if output.exists():
        raise FileExistsError('Use a completely new comparison root; no retry or partial freeze overwrite')
    manifest = combined_manifest(args.original_manifest, args.fresh_manifest)
    provider = executor.provider_identity(require_key=True)
    if provider['model'] != MODEL or provider['provider_headers'] != 'opencode_go':
        raise ValueError('Live MiniMax through OpenCode Go is required in both arms')
    executor.release_files(archive)
    dependency_sha = {p: executor.digest(ROOT / p) for p in DEPENDENCIES}
    adapter()  # Fail before creating a partial freeze if the new audit is unavailable.
    output.mkdir(parents=True)
    manifest_path = output / 'data_manifest.json'
    write_new(manifest_path, manifest)
    numeric = {k: v for k, v in SETTINGS.items() if k not in {'policy', 'llm_loop', 'llm_features'}}
    protocols = {}
    for arm in ARMS:
        root = output / 'arms' / arm
        executor.freeze(argparse.Namespace(manifest=manifest_path, archive=archive,
            previous_archive=archive, case=None, output_root=root, **numeric))
        path = root / 'protocol.json'
        protocols[arm] = {'path': str(path), 'sha256': executor.digest(path)}
    references.freeze(argparse.Namespace(manifest=args.fresh_manifest.resolve(),
        output_root=output / 'references', **REFERENCE_SETTINGS))
    refpath = output / 'references/reference_plan.json'
    execution = executor.verify_protocol(Path(protocols[ARMS[0]]['path']))
    plan = {'schema_version': 1, 'purpose': PURPOSE, 'created_utc': executor.utc(),
        'original_manifest': str(args.original_manifest.resolve()), 'fresh_manifest': str(args.fresh_manifest.resolve()),
        'manifest': str(manifest_path), 'manifest_sha256': executor.digest(manifest_path),
        'archive': str(archive), 'archive_sha256': executor.digest(archive),
        'dependency_sha256': dependency_sha, 'executor_protocols': protocols,
        'reference_plan': str(refpath), 'reference_plan_sha256': executor.digest(refpath),
        'settings': copy.deepcopy(SETTINGS), 'reference_settings': copy.deepcopy(REFERENCE_SETTINGS),
        'cases': list(CASES), 'arms': list(ARMS), 'toolkit_enabled': ENABLED,
        'schedule': schedule(), 'expected_agent_runs': 8, 'expected_reference_runs': 2,
        'provider': provider, 'executor_compatibility': COMPATIBILITY,
        'old_results_reused': False, 'source_changes_allowed': False, 'credentials_saved': False,
        'quality_gain_required': False, 'independent_references': True,
        'outer_label_policy': 'All eight agent and two reference completion receipts must verify before any outer label load. One evaluation only, failures retained.',
        'run_order': 'Four concurrent off/on pairs in case order; then the two references concurrently. No evaluation between runs.',
        'controlled_environment_difference': {'FRANKEN_LLM_TOOLKIT': {'toolkit_off': '0', 'toolkit_on': '1'}},
        **{k: execution[k] for k in ('evaluation_scope', 'case_evaluation_scope', 'selection_rule')},
        'limitations': LIMITATIONS}
    write_new(output / 'comparison_plan.json', plan)
    verify(output / 'comparison_plan.json')
    print(json.dumps({'plan': str(output / 'comparison_plan.json'), 'archive_sha256': plan['archive_sha256'],
                      'agent_runs': 8, 'reference_runs': 2, 'outer_labels_opened': False}))
    return 0


def verify(path):
    path = Path(path).resolve()
    plan = executor.read_json(path)
    expected = {'schema_version': 1, 'purpose': PURPOSE, 'settings': SETTINGS,
        'reference_settings': REFERENCE_SETTINGS, 'cases': list(CASES), 'arms': list(ARMS),
        'toolkit_enabled': ENABLED, 'schedule': schedule(), 'expected_agent_runs': 8,
        'expected_reference_runs': 2, 'executor_compatibility': COMPATIBILITY,
        'old_results_reused': False, 'source_changes_allowed': False, 'independent_references': True,
        'quality_gain_required': False, 'limitations': LIMITATIONS,
        'controlled_environment_difference': {'FRANKEN_LLM_TOOLKIT': {'toolkit_off': '0', 'toolkit_on': '1'}}}
    if any(plan.get(k) != v for k, v in expected.items()) or set(plan['dependency_sha256']) != set(DEPENDENCIES):
        raise ValueError('Comparison plan differs from the ten-run contract')
    if Path(plan['manifest']) != path.parent / 'data_manifest.json':
        raise ValueError('Combined manifest must belong to this comparison')
    sealed = [(Path(plan['manifest']), plan['manifest_sha256']), (Path(plan['archive']), plan['archive_sha256'])]
    sealed += [(ROOT / p, value) for p, value in plan['dependency_sha256'].items()]
    sealed += [(Path(plan['reference_plan']), plan['reference_plan_sha256'])]
    for file, expected_sha in sealed:
        if executor.digest(file) != expected_sha:
            raise ValueError('Frozen comparison dependency changed: ' + str(file))
    if executor.read_json(Path(plan['manifest'])) != combined_manifest(plan['original_manifest'], plan['fresh_manifest']):
        raise ValueError('Source manifests no longer match the fixed combined inputs')
    if (plan['provider']['model'] != MODEL or plan['provider']['provider_headers'] != 'opencode_go'
            or set(plan['executor_protocols']) != set(ARMS)):
        raise ValueError('Provider or arm contract changed')
    executions = {}
    for arm in ARMS:
        item = plan['executor_protocols'][arm]
        pp = Path(item['path'])
        if pp != path.parent / 'arms' / arm / 'protocol.json' or executor.digest(pp) != item['sha256']:
            raise ValueError('Wrong arm protocol origin')
        execution = executor.verify_protocol(pp)
        if (execution['settings'] != SETTINGS or execution['provider'] != plan['provider']
                or list(execution['cases']) != list(CASES)
                or execution['archive_sha256'] != plan['archive_sha256']
                or execution['previous_archive_sha256'] != plan['archive_sha256']
                or execution['manifest'] != plan['manifest'] or execution['manifest_sha256'] != plan['manifest_sha256']
                or any(execution[k] != plan[k] for k in ('evaluation_scope', 'case_evaluation_scope', 'selection_rule'))):
            raise ValueError('Arm source, settings, case scope or provider changed')
        executions[arm] = execution
    refpath = Path(plan['reference_plan'])
    if refpath != path.parent / 'references/reference_plan.json':
        raise ValueError('Reference plan must belong to the comparison')
    refplan = references.read_plan(refpath)
    if (any(refplan.get(k) != v for k, v in REFERENCE_SETTINGS.items())
            or refplan['manifest'] != plan['fresh_manifest'] or list(refplan['cases']) != list(FRESH)):
        raise ValueError('Reference settings or cases differ from the fixed contract')
    for entry in refplan['cases'].values():
        references.verify_inputs(entry)
    return plan, executions


class ToolkitSubprocess:
    """Inject only a trusted flag into the exact legacy solution subprocess."""
    def __init__(self, delegate, arm, cpus, destination):
        self.delegate, self.arm, self.cpus, self.destination = delegate, arm, cpus, Path(destination)
        self.injections = 0

    def __getattr__(self, name):
        return getattr(self.delegate, name)

    def Popen(self, command, **kwargs):
        expected = ['taskset', '-c', self.cpus, sys.executable, 'solution.py', 'task.md']
        if command != expected or self.injections:
            raise ValueError('Unexpected subprocess at toolkit environment boundary')
        env = dict(kwargs['env'])
        if env.get('FRANKEN_LLM') != '1' or 'FRANKEN_LLM_TOOLKIT' in env:
            raise ValueError('Executor must build an adaptive environment without an inherited toolkit override')
        env['FRANKEN_LLM_TOOLKIT'] = '1' if ENABLED[self.arm] else '0'
        kwargs['env'] = env
        # No API URL/key, arbitrary inherited environment, or private profile is saved.
        controlled = {k: v for k, v in env.items() if k.startswith('FRANKEN_') or k in
                      ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS')}
        write_new(self.destination, {'arm': self.arm, 'toolkit_enabled': ENABLED[self.arm],
            'command': command, 'controlled_environment': controlled, 'only_injected_key': 'FRANKEN_LLM_TOOLKIT'})
        self.injections += 1
        return self.delegate.Popen(command, **kwargs)


def _artifact_hashes(directory):
    """Hashes only saved JSON/log source evidence and the frozen submission bytes."""
    directory = Path(directory)
    files = [directory / n for n in ('result.json', 'prediction_freeze.json', 'launch.json',
        'task/submission.csv', 'task/frankenml_report.json', 'task/frankenml_runtime.json')]
    work = directory / 'task/frankenml_runs'
    for pattern in ('*/llm_events.jsonl', '*/**/request.json', '*/**/result.json'):
        files.extend(work.glob(pattern))
    out = {}
    for file in sorted(set(files)):
        if file.is_file():
            if not file.resolve().is_relative_to(directory.resolve()):
                raise ValueError('Evidence artifact escapes the run directory')
            out[str(file.relative_to(directory))] = executor.digest(file)
    return out


def toolkit_evidence(directory, arm):
    directory = Path(directory)
    expected = ENABLED[arm]
    errors, workers, configurations = [], [], []
    report_path = directory / 'task/frankenml_report.json'
    report = executor.read_json(report_path) if report_path.exists() else {}
    usage = report.get('llm_usage') or {}
    if usage.get('toolkit_enabled') is not expected or usage.get('enabled') is not True:
        errors.append('Planner summary missing or toolkit/live-LLM flag differs')
    for path in sorted((directory / 'task/frankenml_runs').glob('*/llm_events.jsonl')):
        for event in executor.jsonl(path):
            if event.get('event') == 'configuration':
                record = {k: event.get(k) for k in ('enabled', 'configured', 'toolkit_enabled', 'model',
                    'max_calls', 'max_output_tokens', 'loop', 'features_enabled')}
                configurations.append(record)
                if (event.get('toolkit_enabled') is not expected or event.get('enabled') is not True
                        or event.get('configured') is not True or event.get('model') != MODEL
                        or event.get('max_calls') != 12 or event.get('max_output_tokens') != 64000
                        or event.get('loop') != 'adaptive' or event.get('features_enabled') is not True):
                    errors.append('Planner configuration differs from declared live arm')
    if len(configurations) != 1:
        errors.append('Exactly one planner configuration must be saved')
    observed_results = set()
    for path in sorted((directory / 'task/frankenml_runs').glob('*/**/request.json')):
        request = executor.read_json(path)
        if not isinstance(request, dict) or 'candidate' not in request or 'work_dir' not in request:
            continue  # Generated feature-code sandbox requests are not trusted fit requests.
        result_path = path.with_name('result.json')
        item = {'request': str(path.relative_to(directory)), 'request_sha256': executor.digest(path),
            'request_toolkit_enabled': request.get('toolkit_enabled'), 'result_exists': result_path.exists()}
        if request.get('toolkit_enabled') is not expected:
            errors.append('Worker request toolkit flag differs: ' + item['request'])
        if result_path.exists():
            observed_results.add(result_path)
            result = executor.read_json(result_path)
            item.update(result_sha256=executor.digest(result_path), result_toolkit_enabled=result.get('toolkit_enabled'))
            if result.get('toolkit_enabled') is not expected:
                errors.append('Worker result toolkit flag differs: ' + item['request'])
        workers.append(item)
    for path in sorted((directory / 'task/frankenml_runs').glob('*/**/result.json')):
        if path in observed_results:
            continue
        result = executor.read_json(path)
        if isinstance(result, dict) and any(k in result for k in ('actual_training_rows', 'toolkit_enabled')):
            errors.append('Orphan trusted worker result has no verified request: ' + str(path.relative_to(directory)))
    if not workers or not any(w['result_exists'] for w in workers):
        errors.append('No completed trusted worker evidence')
    return {'passed': not errors, 'expected_toolkit_enabled': expected, 'planner_summary_toolkit_enabled': usage.get('toolkit_enabled'),
        'configurations': configurations, 'worker_requests': len(workers),
        'worker_results': sum(w['result_exists'] for w in workers), 'workers': workers, 'errors': errors,
        'missing_result_scope': 'Failed/timed-out workers may have requests without results; all existing full/search/secondary worker results must carry the correct Boolean flag.'}


def budget_matches(result, arm):
    runtime, usage = result.get('runtime') or {}, (result.get('report') or {}).get('llm_usage') or {}
    start, end = map(int, CPUS[arm].split('-'))
    return (runtime.get('budget_seconds') == 10620 and runtime.get('threads') == 8
        and runtime.get('memory_limit_mb') == 26000 and runtime.get('affinity_cpus') == list(range(start, end + 1))
        and usage.get('max_calls') == 12 and usage.get('max_output_tokens') == 64000
        and usage.get('enabled') is True and usage.get('toolkit_enabled') is ENABLED[arm])


def agent_receipt(plan_path, plan, executions, case, arm, returncode, error):
    pp = plan['executor_protocols'][arm]['path']
    directory = Path(pp).parent / 'runs/adaptive' / case
    row, origin_error = None, None
    try:
        row = origin_receipt(pp, executions[arm], case, 'adaptive')
    except Exception as exc:
        origin_error = safe_error(exc)
    try:
        evidence = toolkit_evidence(directory, arm)
    except Exception as exc:
        evidence = {'passed': False, 'errors': [safe_error(exc)]}
    injection = Path(plan_path).parent / 'receipts' / arm / case / 'environment_injection.json'
    injection_data = executor.read_json(injection) if injection.exists() else None
    injected = (isinstance(injection_data, dict) and injection_data.get('arm') == arm
        and injection_data.get('toolkit_enabled') is ENABLED[arm]
        and injection_data.get('only_injected_key') == 'FRANKEN_LLM_TOOLKIT'
        and injection_data.get('controlled_environment', {}).get('FRANKEN_LLM_TOOLKIT') == str(int(ENABLED[arm])))
    passed = (error is None and returncode == 0 and row is not None and row['result'].get('passed_pre_outer') is True
              and evidence['passed'] and injected and budget_matches(row['result'], arm))
    return {'schema_version': 1, 'kind': 'agent', 'case': case, 'arm': arm, 'completed': True,
        'passed': passed, 'failure_retained': not passed, 'returncode': returncode,
        'error': error, 'origin_error': origin_error, 'origin_available': row is not None,
        'plan_sha256': executor.digest(plan_path), 'archive_sha256': plan['archive_sha256'],
        'executor_protocol_sha256': plan['executor_protocols'][arm]['sha256'],
        'outer_labels_opened': False, 'run_directory': str(directory),
        'environment_injection_sha256': executor.digest(injection) if injection.exists() else None,
        'injection_verified': injected, 'toolkit_evidence': evidence,
        'artifacts_sha256': _artifact_hashes(directory)}


def run(args):
    plan, executions = verify(args.protocol)
    if args.case not in CASES or args.arm not in ARMS or args.cpus != CPUS[args.arm]:
        raise ValueError('Run does not match the frozen schedule')
    if executor.provider_identity(require_key=True) != plan['provider']:
        raise ValueError('Provider differs from the frozen identity')
    attempt = args.protocol.resolve().parent / 'receipts' / args.arm / args.case
    write_new(attempt / 'attempt_started.json', {'started_utc': executor.utc(),
        'case': args.case, 'arm': args.arm, 'plan_sha256': executor.digest(args.protocol)})
    previous = executor.subprocess, executor.prediction_frame, executor.audit_research
    code, error = 2, None
    try:
        executor.subprocess = ToolkitSubprocess(previous[0], args.arm, args.cpus, attempt / 'environment_injection.json')
        executor.prediction_frame, executor.audit_research = adapter().prediction_frame, adapter().audit_research
        code = executor.run(argparse.Namespace(protocol=Path(plan['executor_protocols'][args.arm]['path']),
            case=args.case, mode='adaptive', cpus=args.cpus))
    except Exception as exc:
        error = safe_error(exc)
    finally:
        executor.subprocess, executor.prediction_frame, executor.audit_research = previous
    receipt = agent_receipt(args.protocol, plan, executions, args.case, args.arm, code, error)
    write_new(attempt / 'harness_receipt.json', receipt)
    print(json.dumps({'case': args.case, 'arm': args.arm, 'passed': receipt['passed'],
                      'origin_available': receipt['origin_available'], 'toolkit_evidence_passed': receipt['toolkit_evidence']['passed']}))
    return 0 if receipt['passed'] else 1


def reference_origin(plan, case):
    directory = Path(plan['reference_plan']).parent / 'runs' / case
    path = directory / 'harness_receipt.json'
    receipt = executor.read_json(path)
    prediction, result = directory / 'submission.csv', directory / 'worker_result.json'
    if (receipt.get('case') != case or receipt.get('completed') is not True
            or receipt.get('reference_plan_sha256') != plan['reference_plan_sha256']
            or receipt.get('outer_scored') is not False):
        raise ValueError('Missing or mismatched reference completion')
    if receipt.get('prediction_sha256') != (executor.digest(prediction) if prediction.exists() else None):
        raise ValueError('Reference prediction changed after receipt')
    if result.exists():
        try:
            saved = executor.read_json(result)
        except Exception:
            saved = None
        if receipt.get('worker_result') != saved:
            raise ValueError('Reference worker result changed after receipt')
    elif receipt.get('worker_result') is not None:
        raise ValueError('Reference result was removed')
    if receipt.get('passed') and (not prediction.exists() or receipt.get('prediction_usable') is not True
            or receipt.get('returncode') != 0 or receipt.get('timeout') is not False):
        raise ValueError('Invalid successful reference receipt')
    return {'receipt': receipt, 'prediction_path': str(prediction), 'receipt_sha256': executor.digest(path),
        'prediction_sha256': receipt.get('prediction_sha256'),
        'worker_result_sha256': executor.digest(result) if result.exists() else None}


def reference_artifacts(plan, case):
    directory = Path(plan['reference_plan']).parent / 'runs' / case
    return {name: executor.digest(directory / name) for name in
            ('harness_receipt.json', 'worker_result.json', 'submission.csv') if (directory / name).exists()}


def run_reference(args):
    plan, _ = verify(args.protocol)
    if args.case not in FRESH:
        raise ValueError('References are only preregistered for the two new cases')
    start, end = map(int, REFERENCE_CPUS[args.case].split('-'))
    if sorted(os.sched_getaffinity(0)) != list(range(start, end + 1)):
        raise ValueError('Run the reference driver under its scheduled taskset CPU partition')
    attempt = args.protocol.resolve().parent / 'receipts/reference' / args.case
    write_new(attempt / 'attempt_started.json', {'case': args.case, 'started_utc': executor.utc(),
        'plan_sha256': executor.digest(args.protocol), 'affinity_cpus': sorted(os.sched_getaffinity(0))})
    code, error = 2, None
    try:
        code = references.run(argparse.Namespace(protocol=Path(plan['reference_plan']), case=args.case))
    except Exception as exc:
        error = safe_error(exc)
    origin, origin_error = None, None
    try:
        origin = reference_origin(plan, args.case)
    except Exception as exc:
        origin_error = safe_error(exc)
    write_new(attempt / 'harness_receipt.json', {'kind': 'reference', 'case': args.case, 'completed': True,
        'plan_sha256': executor.digest(args.protocol), 'reference_plan_sha256': plan['reference_plan_sha256'],
        'returncode': code, 'error': error, 'origin_error': origin_error, 'origin': origin,
        'artifacts_sha256': reference_artifacts(plan, args.case),
        'affinity_cpus': sorted(os.sched_getaffinity(0)), 'outer_labels_opened': False,
        'passed': error is None and origin is not None and code == 0 and origin['receipt'].get('passed') is True})
    return code if error is None else 2


def completed(path, plan, executions):
    """All ten finished attempts, including failure, before any label load."""
    agents, refs = {}, {}
    root = Path(path).resolve().parent
    for case in CASES:
        for arm in ARMS:
            receipt_path = root / 'receipts' / arm / case / 'harness_receipt.json'
            saved = executor.read_json(receipt_path)
            expected = agent_receipt(path, plan, executions, case, arm, saved['returncode'], saved['error'])
            if saved != expected or saved.get('completed') is not True:
                raise ValueError('Missing or changed agent receipt: ' + arm + '/' + case)
            row = None
            if saved['origin_available']:
                row = origin_receipt(plan['executor_protocols'][arm]['path'], executions[arm], case, 'adaptive')
                launch = executor.read_json(Path(row['result_path']).parent / 'launch.json')
                if (launch.get('settings') != SETTINGS or launch.get('cpus') != CPUS[arm]
                        or launch.get('protocol_sha256') != plan['executor_protocols'][arm]['sha256']
                        or launch.get('archive_sha256') != plan['archive_sha256']
                        or launch.get('case') != case or launch.get('mode') != 'adaptive'):
                    raise ValueError('Agent launch differs from frozen adaptive schedule')
            agents[(case, arm)] = {'receipt': saved, 'origin': row, 'harness_receipt_sha256': executor.digest(receipt_path)}
    for case in FRESH:
        receipt_path = root / 'receipts/reference' / case / 'harness_receipt.json'
        saved = executor.read_json(receipt_path)
        start, end = map(int, REFERENCE_CPUS[case].split('-'))
        if (saved.get('kind') != 'reference' or saved.get('case') != case or saved.get('completed') is not True
                or saved.get('plan_sha256') != executor.digest(path)
                or saved.get('reference_plan_sha256') != plan['reference_plan_sha256']
                or saved.get('affinity_cpus') != list(range(start, end + 1))
                or saved.get('outer_labels_opened') is not False):
            raise ValueError('Missing or mismatched reference wrapper receipt')
        if saved.get('artifacts_sha256') != reference_artifacts(plan, case):
            raise ValueError('Reference partial or completed artifacts changed after receipt')
        origin = saved.get('origin')
        if origin is not None:
            if reference_origin(plan, case) != origin:
                raise ValueError('Reference artifacts changed after wrapper receipt')
        elif saved.get('passed') is not False or not saved.get('origin_error'):
            raise ValueError('Missing reference origin must remain an explicit failure')
        should_pass = (saved.get('error') is None and origin is not None and saved.get('returncode') == 0
                       and origin['receipt'].get('passed') is True)
        if saved.get('passed') is not should_pass:
            raise ValueError('Reference wrapper success differs from actual completion')
        refs[case] = {'receipt': saved, 'origin': origin, 'harness_receipt_sha256': executor.digest(receipt_path)}
    return agents, refs


def activity(result):
    report, runtime = result.get('report') or {}, result.get('runtime') or {}
    usage = report.get('llm_usage') or {}
    return {'wall_seconds': result.get('wall_seconds'), 'runtime_status': runtime.get('status'),
        'trials_attempted': report.get('trials_attempted'), 'trials_successful': report.get('trials_successful'),
        'refits_successful': report.get('refits_successful'), 'api_attempts': usage.get('calls_attempted'),
        'valid_api_responses': usage.get('successful_calls'), 'api_wall_seconds': usage.get('wall_seconds'),
        'observed_completion_tokens': usage.get('completion_tokens_observed'),
        'output_budget_charged': usage.get('output_budget_charged'),
        'toolkit_enabled': usage.get('toolkit_enabled'), 'research_action_count': result.get('research_action_count'),
        'secondary_fit_count': (result.get('research_audit') or {}).get('secondary_fit_count'),
        'stopping_reason_note': 'Saved engine events and budget counters are needed; elapsed time alone is not the stopping cause.'}


def evaluate(args):
    import numpy as np
    import pandas as pd
    plan, executions = verify(args.protocol)
    agents, refs = completed(args.protocol, plan, executions)
    root = args.protocol.resolve().parent
    if (root / 'comparison.json').exists():
        raise FileExistsError('Comparison is immutable')
    write_new(root / 'evaluation_started.json', {'started_utc': executor.utc(),
        'plan_sha256': executor.digest(args.protocol), 'all_eight_agents_two_references_completed_before_labels': True})
    rows = []
    for case in CASES:
        info = executions[ARMS[0]]['cases'][case]
        meta = info['metadata']
        entry = {'case': case, 'metric': meta['metric'], 'task_type': meta['task_type'], 'arms': {},
            'evaluation_scope': plan['case_evaluation_scope'][case]}
        error = None
        try:
            train = pd.read_csv(Path(info['path']) / 'data/train.csv', dtype={c: str for c in meta['id_columns']})
            with np.load(info['evaluator_path'], allow_pickle=False) as answers:
                truth, expected_ids = answers['y_true'], answers['row_ids'].astype(str)
        except Exception as exc:
            error = safe_error(exc)

        def score(prediction_path, usable=True):
            if error is not None: return {}, error
            if not usable: return {}, 'Completed attempt did not produce a usable frozen prediction'
            try:
                pred, test, _, outputs = metrics.prediction_frame(prediction_path, info)
                if not np.array_equal(test[meta['id_columns'][0]].astype(str), expected_ids):
                    raise ValueError('Evaluator IDs differ from frozen input order')
                return metrics.metric_values(meta, truth, pred[outputs].to_numpy(), train, test), None
            except Exception as exc:
                return {}, safe_error(exc)

        for arm in ARMS:
            record = agents[(case, arm)]
            origin = record['origin']
            result = origin['result'] if origin else {}
            scores, score_error = score(origin['prediction_path'] if origin else '',
                                        bool(origin and origin['prediction_sha256']))
            entry['arms'][arm] = {'outer_metrics': scores, 'error': score_error,
                'passed': record['receipt']['passed'] and score_error is None,
                'passed_pre_outer': record['receipt']['passed'], 'activity': activity(result),
                'failure_diagnostics': result.get('failure_diagnostics'),
                'llm_audit': result.get('llm_audit'), 'research_audit': result.get('research_audit'),
                'split_hash': (result.get('report') or {}).get('split_hash'),
                'harness_receipt_sha256': record['harness_receipt_sha256'],
                'toolkit_evidence_passed': record['receipt']['toolkit_evidence']['passed']}
        off, on = (entry['arms'][arm] for arm in ARMS)
        entry['same_inner_split'] = off['split_hash'] is not None and off['split_hash'] == on['split_hash']
        sign = -1 if meta['metric'] == 'rmse' else 1
        if all(meta['metric'] in a['outer_metrics'] for a in (off, on)):
            a, b = on['outer_metrics'][meta['metric']], off['outer_metrics'][meta['metric']]
            entry['toolkit_on_vs_off_utility_gain'] = sign * (a - b)
        if case in refs:
            record, origin = refs[case], refs[case]['origin']
            scores, score_error = score(origin['prediction_path'] if origin else '',
                bool(origin and origin['receipt'].get('prediction_usable')))
            entry['reference'] = {'outer_metrics': scores, 'error': score_error,
                'passed': record['receipt']['passed'] and score_error is None,
                'settings': REFERENCE_SETTINGS, 'unequal_agent_wall_budget': True,
                'harness_receipt_sha256': record['harness_receipt_sha256']}
            if meta['metric'] in scores:
                entry['arm_vs_reference_utility_gain'] = {arm: sign * (row['outer_metrics'][meta['metric']] - scores[meta['metric']])
                    for arm, row in entry['arms'].items() if meta['metric'] in row['outer_metrics']}
        rows.append(entry)
        executor.write_json(root / 'evaluation_progress.json', {'completed_cases': rows})
    gates = {'all_eight_agents_two_references_completed_before_labels': True,
        'all_agent_runs_valid': all(row['passed'] for case in rows for row in case['arms'].values()),
        'all_reference_runs_valid': all(case['reference']['passed'] for case in rows if 'reference' in case),
        'same_inner_splits': all(case['same_inner_split'] for case in rows)}
    result = {'plan_sha256': executor.digest(args.protocol), 'evaluated_utc': executor.utc(),
        'archive_sha256': plan['archive_sha256'], 'provider': plan['provider'], 'cases': rows,
        'gates': gates, 'passed': all(gates.values()), 'quality_gain_required': False,
        'limitations': LIMITATIONS, 'evaluation_scope': plan['evaluation_scope'], 'settings': SETTINGS,
        'reference_settings': REFERENCE_SETTINGS, 'selection_rule': plan['selection_rule']}
    write_new(root / 'comparison.json', result)
    print(json.dumps({'comparison': str(root / 'comparison.json'), 'gates': gates}))
    return 0 if result['passed'] else 1


def suite(args):
    plan, _ = verify(args.protocol)
    root = args.protocol.resolve().parent
    write_new(root / 'suite_started.json', {'started_utc': executor.utc(), 'plan_sha256': executor.digest(args.protocol)})
    outcomes = []
    batches = [[r for r in schedule() if r['kind'] == 'agent' and r['case'] == case] for case in CASES]
    batches.append([r for r in schedule() if r['kind'] == 'reference'])
    for batch in batches:
        children = []
        for item in batch:
            suffix = item.get('arm', 'reference')
            log = (root / ('driver_' + item['case'] + '_' + suffix + '.log')).open('x')
            command = [sys.executable, str(Path(__file__).resolve()),
                'run' if item['kind'] == 'agent' else 'run-reference', '--protocol', str(args.protocol.resolve()), '--case', item['case']]
            if item['kind'] == 'agent':
                command += ['--arm', item['arm'], '--cpus', item['cpus']]
            else:
                command = ['taskset', '-c', item['cpus'], *command]
            try:
                process = subprocess.Popen(command, env=os.environ.copy(), stdout=log, stderr=subprocess.STDOUT)
                children.append((item, process, log))
            except OSError as exc:
                log.close()
                outcomes.append({**item, 'returncode': 2, 'launch_error': safe_error(exc)})
                # No process ran, so no fabricated inner completion is written.
                # The retained suite failure blocks evaluation until explicitly resolved in a new suite.
        for item, process, log in children:
            code = process.wait(); log.close()
            outcomes.append({**item, 'returncode': code, 'finished_utc': executor.utc()})
            executor.write_json(root / 'suite_progress.json', {'completed': outcomes, 'outer_labels_opened': False})
        print(json.dumps({'batch_completed': batch, 'returncodes': [r['returncode'] for r in outcomes[-len(batch):]]}), flush=True)
    write_new(root / 'suite_finished.json', {'completed': outcomes, 'outer_labels_opened': False})
    return 0 if len(outcomes) == 10 and all(r['returncode'] == 0 for r in outcomes) else 1


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    p = sub.add_parser('freeze')
    p.add_argument('--original-manifest', type=Path, required=True)
    p.add_argument('--fresh-manifest', type=Path, required=True)
    p.add_argument('--archive', type=Path, required=True)
    p.add_argument('--output-root', type=Path, required=True)
    for name in ('run', 'run-reference', 'suite', 'validate', 'evaluate'):
        p = sub.add_parser(name); p.add_argument('--protocol', type=Path, required=True)
        if name in ('run', 'run-reference'): p.add_argument('--case', required=True)
        if name == 'run':
            p.add_argument('--arm', choices=ARMS, required=True); p.add_argument('--cpus', required=True)
    args = parser.parse_args(argv)
    if args.command == 'validate':
        plan, _ = verify(args.protocol)
        print(json.dumps({'valid': True, 'agent_runs': 8, 'reference_runs': 2, 'cases': plan['cases'], 'outer_labels_opened': False}))
        return 0
    return {'freeze': freeze, 'run': run, 'run-reference': run_reference, 'suite': suite, 'evaluate': evaluate}[args.command](args)


if __name__ == '__main__':
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(json.dumps({'error': safe_error(exc)}), file=sys.stderr)
        raise SystemExit(2)
