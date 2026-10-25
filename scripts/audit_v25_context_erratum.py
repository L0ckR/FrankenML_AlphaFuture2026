#!/usr/bin/env python3
"""Read-only context-schema erratum; never scores or rewrites frozen results."""
from __future__ import annotations

import argparse
import ast
import hashlib
import importlib.util
import json
from pathlib import Path
import zipfile

ROOT = Path(__file__).resolve().parents[1]
RUNNER = ROOT / 'scripts/run_v25_subset_comparison.py'
ERRATUM = 'v25_initial_configuration_has_no_context_budget_v1'


def digest(path):
    value = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 ** 2), b''):
            value.update(block)
    return value.hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def load_runner():
    spec = importlib.util.spec_from_file_location('_v25_context_erratum_frozen_runner', RUNNER)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def source_configuration_contract(source):
    """Derive the literal initial-event fields from the exact bound source."""
    calls = [node for node in ast.walk(ast.parse(source)) if isinstance(node, ast.Call)
             and isinstance(node.func, ast.Attribute) and node.func.attr == '_log'
             and node.args and isinstance(node.args[0], ast.Constant)
             and node.args[0].value == 'configuration']
    require(len(calls) == 1 and len(calls[0].args) == 2
            and isinstance(calls[0].args[1], ast.Dict), 'Unknown initial configuration logging schema')
    keys = calls[0].args[1].keys
    require(all(isinstance(key, ast.Constant) and isinstance(key.value, str) for key in keys),
            'Dynamic initial configuration schema is unsupported by this narrow erratum')
    names = sorted(key.value for key in keys)
    require(len(names) == len(set(names)), 'Duplicate configuration source fields')
    return {'source_sha256': hashlib.sha256(source.encode()).hexdigest(), 'literal_fields': names,
            'contains_context_budget': 'context_budget' in names}


def audit_context(runner, environment, usage, events, source):
    """Only absent init-event budget is exempted; all observed budgets stay strict."""
    contract = source_configuration_contract(source)
    configurations = [row for row in events if row.get('event') == 'configuration']
    missing_allowed = not contract['contains_context_budget']
    filtered = [row for row in events if not (row.get('event') == 'configuration'
                and 'context_budget' not in row and missing_allowed)]
    corrected = runner.context_audit('subset_v25', environment, usage, filtered)
    if len(configurations) != 1:
        corrected['errors'].append({'reason': 'exactly_one_initial_configuration_event_required'})
    corrected['passed'] = not corrected['errors']
    return {'source_contract': contract, 'absent_initial_budget_allowed': missing_allowed,
            'initial_configuration_count': len(configurations),
            'initial_configuration_budget_absent': bool(configurations and 'context_budget' not in configurations[0]),
            'corrected_context_audit': corrected}


def corrected_technical_status(receipt, context):
    checks = dict(receipt['checks'])
    checks['release_context_policy'] = context['passed']
    # This supplement cannot erase process failures or any unrelated failed gate.
    passed = receipt.get('completed') is True and not receipt.get('error') and bool(checks) \
        and all(value is True for value in checks.values())
    return {'passed': passed, 'checks': checks, 'check_counts': check_counts(checks),
            'failed_checks': [key for key, value in checks.items() if value is not True]}


def check_counts(checks):
    return {'total': len(checks), 'passed': sum(value is True for value in checks.values()),
            'failed': sum(value is not True for value in checks.values())}


def checked_artifact(directory, relative, receipt, observed):
    path = (directory / relative).resolve()
    require(path.is_relative_to(directory.resolve()), 'Receipt artifact escapes attempt directory')
    expected = receipt['artifact_sha256'].get(relative)
    require(expected is not None and digest(path) == expected, 'Receipt artifact hash mismatch: ' + relative)
    observed[relative] = expected
    return path


def verify_receipt(runner, plan, protocol, job, source):
    directory = protocol.parent / 'runs' / job['arm'] / job['case']
    receipt_path = directory / 'harness_receipt.json'
    receipt = read(receipt_path)
    require(receipt.get('completed') is True, 'Receipt is incomplete')
    require(receipt['job'] == job and receipt['plan_sha256'] == digest(protocol), 'Receipt identity mismatch')
    require(receipt['archive'] == read(plan['candidate_binding'])['archive'], 'Receipt uses another archive')
    observed = {}
    environment = read(checked_artifact(directory, 'environment.json', receipt, observed))
    evidence = read(checked_artifact(directory, 'evidence.json', receipt, observed))
    report = read(checked_artifact(directory, 'task/frankenml_report.json', receipt, observed))
    require(evidence['report'] == report, 'Saved evidence report differs from sealed report')
    usage = report['llm_usage']
    require(evidence['activity']['llm_usage'] == usage, 'Usage receipt differs from sealed report')
    work = Path(report['run_directory']).resolve()
    require(work.is_relative_to((directory / 'task').resolve()), 'Reported run directory escapes task')
    relative = str((work / 'llm_events.jsonl').relative_to(directory.resolve()))
    event_path = checked_artifact(directory, relative, receipt, observed)
    events = [json.loads(line) for line in event_path.read_text().splitlines() if line.strip()]
    raw = runner.context_audit('subset_v25', environment, usage, events)
    require(raw == evidence['context_audit'] == evidence['activity']['context_admission'],
            'Raw context failure cannot be reproduced from sealed artifacts')
    require(receipt['checks']['release_context_policy'] is raw['passed'], 'Raw context flag mismatch')
    result = audit_context(runner, environment, usage, events, source)
    corrected = result['corrected_context_audit']
    raw_reasons = [error.get('reason') for error in raw['errors']]
    applied = raw['passed'] is False and corrected['passed'] is True
    require(not applied or raw_reasons == ['qwen_reference_context_configuration'],
            'Correction would erase an unrelated raw context failure')
    return {'case': job['case'], 'arm': job['arm'], 'status': 'verified',
            'receipt_path': str(receipt_path), 'receipt_sha256': digest(receipt_path),
            'verified_context_artifact_sha256': observed, 'raw_technical_pass': receipt['passed'],
            'raw_context_pass': raw['passed'], 'raw_context_errors': raw['errors'],
            'raw_technical_checks': receipt['checks'], 'raw_technical_check_counts': check_counts(receipt['checks']),
            'raw_failed_checks': [key for key, value in receipt['checks'].items() if value is not True],
            'erratum_applied': applied, **result,
            'technical_status_with_context_erratum': corrected_technical_status(receipt, corrected)}


def load_context(protocol):
    protocol = Path(protocol).resolve()
    plan = read(protocol)
    require(plan['dependency_sha256'][str(RUNNER)] == digest(RUNNER), 'Frozen runner source changed')
    runner = load_runner()
    plan, _ = runner.verify(protocol, require_candidate=True)
    binding = read(plan['candidate_binding'])
    archive = Path(binding['archive']['path'])
    require(digest(archive) == binding['archive']['sha256'], 'Bound candidate archive changed')
    with zipfile.ZipFile(archive) as release:
        source = release.read('frankenml_llm.py').decode()
    require(hashlib.sha256(source.encode()).hexdigest() == binding['source_files']['frankenml_llm.py'],
            'Bound Planner source differs')
    return protocol, runner, plan, binding, source


def audit_completed_receipt(protocol, case):
    """Observer API: verify one final V25 receipt; raise on absent/invalid evidence.

    Returns raw immutable flags plus separate corrected flags/check counts. Never
    changes the receipt, reads prediction arrays or evaluates an external target.
    """
    protocol, runner, plan, _binding, source = load_context(protocol)
    jobs = [job for job in plan['schedule'] if job['arm'] == 'subset_v25' and job['case'] == case]
    require(len(jobs) == 1, 'Unknown or duplicate V25 case in the frozen schedule')
    result = verify_receipt(runner, plan, protocol, jobs[0], source)
    return {**result, 'erratum_id': ERRATUM, 'plan_sha256': digest(protocol),
            'verifier_sha256': digest(__file__)}


def summarize(protocol):
    protocol, runner, plan, binding, source = load_context(protocol)
    rows = []
    for job in plan['schedule']:
        if job['arm'] != 'subset_v25':
            continue
        receipt = protocol.parent / 'runs' / job['arm'] / job['case'] / 'harness_receipt.json'
        if not receipt.exists():
            rows.append({'case': job['case'], 'arm': job['arm'], 'status': 'pending_receipt'})
            continue
        try:
            rows.append(verify_receipt(runner, plan, protocol, job, source))
        except (KeyError, ValueError, TypeError, OSError) as exc:
            rows.append({'case': job['case'], 'arm': job['arm'], 'status': 'verification_failed',
                         'reason': str(exc), 'receipt_sha256': digest(receipt)})
    return {'schema_version': 1, 'erratum_id': ERRATUM, 'protocol': str(protocol),
            'plan_sha256': digest(protocol), 'candidate_binding_sha256': digest(plan['candidate_binding']),
            'candidate_archive_sha256': binding['archive']['sha256'],
            'verifier_sha256': digest(__file__),
            'tests_sha256': digest(ROOT / 'tests/test_v25_context_erratum.py'),
            'reason': 'Frozen audit wrongly requires context_budget in the initial configuration event. '
                      'The bound source emits this budget in report usage and each request, not that initial event.',
            'valid_contract': 'Exact arm environment, sealed usage summary and every request admission remain mandatory. '
                              'Only an absent initial-event budget supported by the exact source schema is exempted; '
                              'present invalid configuration budgets and every other failed gate remain failures.',
            'scope': 'Context-only receipt hashes and counters, no independent prompt retokenization or MiMo-native tokenizer claim. '
                     'Raw receipts, the frozen runner, archives and all other gates remain unchanged.',
            'scores_read_or_calculated': False, 'prediction_or_outer_arrays_opened': False,
            'fits_or_api_calls': 0, 'original_artifacts_modified': False, 'attempts': rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--protocol', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    require(not args.output.exists(), 'Use a new append-only sidecar output')
    result = summarize(args.protocol)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x') as stream:
        json.dump(result, stream, indent=2, ensure_ascii=False)
        stream.write('\n')
    print(json.dumps({'output': str(args.output), 'sha256': digest(args.output),
                      'verified_receipts': sum(row['status'] == 'verified' for row in result['attempts']),
                      'verification_failures': sum(row['status'] == 'verification_failed' for row in result['attempts']),
                      'corrected_context_passes': sum(row.get('corrected_context_audit', {}).get('passed') is True for row in result['attempts'])}))


if __name__ == '__main__':
    main()
