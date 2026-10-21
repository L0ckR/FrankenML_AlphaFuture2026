#!/usr/bin/env python3
"""Continue a frozen comparison with a new API and explicit reused controls.

Old completion files remain in their original roots and retain their original
protocol hashes. An explicit archive replacement requires new offline runs too.
"""
from __future__ import annotations

import argparse
import copy
from datetime import datetime, timezone
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import run_v16_transfer as runner


def now():
    return datetime.now(timezone.utc).isoformat()


def controlled_protocol(old, new, archive_override=None):
    """Only provider and an explicitly declared current archive may differ."""
    allowed = {'provider', 'created_utc', 'continuation_from_protocol', 'provider_identity_changed', 'continuation_archive_override'}
    expected = dict(old)
    if archive_override is not None:
        expected.update(archive=archive_override['archive'], archive_sha256=archive_override['archive_sha256'])
    return {k: v for k, v in expected.items() if k not in allowed} == {k: v for k, v in new.items() if k not in allowed}


def origin_receipt(protocol_path, protocol, case, mode):
    root = Path(protocol_path).resolve().parent / 'runs' / mode / case
    result_path, receipt_path = root / 'result.json', root / 'prediction_freeze.json'
    result, receipt = runner.read_json(result_path), runner.read_json(receipt_path)
    expected = {'completed': True, 'protocol_sha256': runner.digest(protocol_path), 'case': case, 'mode': mode,
        'archive_sha256': runner.mode_archive(protocol, mode)[1], 'outer_labels_opened': False}
    if (any(result.get(k) != value or receipt.get(k) != value for k, value in expected.items())
            or result.get('completed') is not True or receipt.get('completed') is not True
            or result.get('outer_labels_opened') is not False or receipt.get('outer_labels_opened') is not False):
        raise ValueError('Missing or mismatched original completion: ' + mode + '/' + case)
    prediction = root / 'task/submission.csv'
    sha = result.get('submission_sha256')
    if receipt.get('submission_sha256') != sha:
        raise ValueError('Original prediction receipt mismatch: ' + mode + '/' + case)
    if sha:
        if not prediction.is_file() or runner.digest(prediction) != sha:
            raise ValueError('Original frozen prediction changed: ' + mode + '/' + case)
    elif prediction.exists() or result.get('passed_pre_outer'):
        raise ValueError('Original prediction lacks a completion hash: ' + mode + '/' + case)
    return {'result': result, 'receipt': receipt, 'result_path': str(result_path),
        'receipt_path': str(receipt_path), 'prediction_path': str(prediction),
        'result_sha256': runner.digest(result_path), 'receipt_sha256': runner.digest(receipt_path),
        'prediction_sha256': sha}


def freeze(args):
    old_path = args.previous_protocol.resolve()
    old = runner.verify_protocol(old_path)
    if len(old['cases']) != 2:
        raise ValueError('Continuation requires exactly two sealed cases')
    provider = runner.provider_identity(require_key=True)
    archive_override = None
    if getattr(args, 'archive', None) is not None:
        archive = args.archive.resolve()
        runner.release_files(archive)
        archive_override = {'archive': str(archive), 'archive_sha256': runner.digest(archive)}
    reused_modes = ('previous_offline',) if archive_override is not None else ('previous_offline', 'offline')
    origins = []
    for case in old['cases']:
        for mode in reused_modes:
            receipt = origin_receipt(old_path, old, case, mode)
            origins.append({'case': case, 'mode': mode, 'kind': 'reused_original_control',
                'protocol_path': str(old_path), 'protocol_sha256': runner.digest(old_path),
                **{k: v for k, v in receipt.items() if k not in {'result', 'receipt'}}})
    output = args.output_root.resolve()
    if output == old_path.parent or (output / 'protocol.json').exists() or (output / 'continuation.json').exists():
        raise FileExistsError('Continuation requires a new output root')
    new = copy.deepcopy(old)
    new.update(created_utc=now(), provider=provider, continuation_from_protocol=str(old_path),
               provider_identity_changed=provider != old['provider'])
    if archive_override is not None:
        new.update(archive_override)
        new['continuation_archive_override'] = archive_override
    output.mkdir(parents=True, exist_ok=True)
    new_path = output / 'protocol.json'
    runner.write_json(new_path, new)
    for case in old['cases']:
        for mode in runner.MODES:
            if mode not in reused_modes:
                origins.append({'case': case, 'mode': mode, 'kind': 'new_' + mode + '_run',
                    'protocol_path': str(new_path), 'protocol_sha256': runner.digest(new_path)})
    sidecar = {'schema_version': 1, 'purpose': 'v16_provider_followup_with_original_control_origins',
        'created_utc': now(), 'previous_protocol': str(old_path), 'previous_protocol_sha256': runner.digest(old_path),
        'new_protocol': str(new_path), 'new_protocol_sha256': runner.digest(new_path),
        'continuation_runner_sha256': runner.digest(__file__), 'previous_provider': old['provider'], 'new_provider': provider,
        'provider_identity_changed': provider != old['provider'], 'origins': origins,
        'archive_override': archive_override, 'reused_modes': list(reused_modes),
        'source_archive_changed': archive_override is not None, 'inputs_changed': False,
        'reused_controls_rerun': False, 'old_receipts_copied': False,
        'previous_protocol_completion_claimed': False, 'credentials_saved': False,
        'limitations': [
            'A new continuation, not completion of the previous protocol. Reused controls retain their original protocol, artifacts and execution times; no completion receipt is copied.',
            ('The current source archive is explicitly replaced; both current offline and adaptive runs must be new. Only previous-version controls are reused.' if archive_override else 'The source archive is unchanged; both previous-version and current-version offline controls are reused.'),
            'Settings, case inputs and seeds are unchanged. Adaptive outcomes may change with the provider, model and service availability; this is not an isolated attribution to the provider or an individual code change.',
            'Original diagnostic partitions were exposed in previous development. This is not fresh or independent holdout evidence, a Boosters score or proof of 30+ points.',
            'No positive quality gain is required. Failed completed runs and API errors remain visible.'],
        'evaluation_scope': new['evaluation_scope'], 'case_evaluation_scope': new['case_evaluation_scope']}
    runner.write_json(output / 'continuation.json', sidecar)
    print(json.dumps({'continuation': str(output / 'continuation.json'), 'adaptive_protocol': str(new_path),
                      'reused_controls': 2 * len(reused_modes), 'new_runs': 6 - 2 * len(reused_modes),
                      'source_archive_changed': archive_override is not None,
                      'provider_identity_changed': sidecar['provider_identity_changed']}))
    return 0


def verify(path):
    sidecar = runner.read_json(path)
    if sidecar.get('purpose') != 'v16_provider_followup_with_original_control_origins':
        raise ValueError('Invalid provider continuation')
    if sidecar.get('continuation_runner_sha256') != runner.digest(__file__):
        raise ValueError('Continuation runner changed after freeze')
    old_path, new_path = Path(sidecar['previous_protocol']), Path(sidecar['new_protocol'])
    if runner.digest(old_path) != sidecar['previous_protocol_sha256'] or runner.digest(new_path) != sidecar['new_protocol_sha256']:
        raise ValueError('Origin protocol changed after continuation freeze')
    old, new = runner.verify_protocol(old_path), runner.verify_protocol(new_path)
    override = sidecar.get('archive_override')
    reused_modes = ['previous_offline'] if override is not None else ['previous_offline', 'offline']
    if (not controlled_protocol(old, new, override) or new['provider'] != sidecar['new_provider']
            or old['provider'] != sidecar['previous_provider']
            or new.get('continuation_from_protocol') != str(old_path)
            or sidecar.get('reused_modes') != reused_modes or new.get('continuation_archive_override') != override
            or sidecar.get('source_archive_changed') is not (override is not None)
            or sidecar.get('inputs_changed') is not False
            or sidecar.get('provider_identity_changed') is not (new['provider'] != old['provider'])
            or new.get('provider_identity_changed') is not (new['provider'] != old['provider'])):
        raise ValueError('Provider continuation changed something other than its declared provider')
    expected = {(case, mode) for case in old['cases'] for mode in runner.MODES}
    origins = sidecar.get('origins', [])
    if len(origins) != len(expected) or {(r.get('case'), r.get('mode')) for r in origins} != expected:
        raise ValueError('Exactly six declared mode/case origins are required')
    for origin in origins:
        reused = origin['mode'] in reused_modes
        expected_path = old_path if reused else new_path
        if (origin.get('protocol_path') != str(expected_path)
                or origin.get('protocol_sha256') != runner.digest(expected_path)
                or origin.get('kind') != ('reused_original_control' if reused else 'new_' + origin['mode'] + '_run')):
            raise ValueError('An origin points to the wrong protocol or mode')
        if reused:
            actual = origin_receipt(old_path, old, origin['case'], origin['mode'])
            if any(origin.get(k) != v for k, v in actual.items() if k not in {'result', 'receipt'}):
                raise ValueError('Frozen original control artifact changed')
    return sidecar, new, old


def completed_origins(path, sidecar, new, old):
    """Require all six original-identity receipts before opening any labels."""
    result = {}
    expected = {(case, mode) for case in new['cases'] for mode in runner.MODES}
    if len(sidecar['origins']) != len(expected):
        raise ValueError('Incomplete six-run continuation barrier')
    for origin in sidecar['origins']:
        reused = origin.get('kind') == 'reused_original_control'
        protocol = old if reused else new
        actual = origin_receipt(origin['protocol_path'], protocol, origin['case'], origin['mode'])
        if reused and any(origin.get(k) != v for k, v in actual.items() if k not in {'result', 'receipt'}):
            raise ValueError('Reused original control changed before evaluation')
        actual['origin'] = {**origin, **{k: actual[k] for k in ('result_sha256', 'receipt_sha256', 'prediction_sha256')}}
        result[(origin['case'], origin['mode'])] = actual
    if set(result) != expected:
        raise ValueError('Incomplete six-run continuation barrier')
    return result


def run(args):
    sidecar, new, old = verify(args.protocol)
    if args.case not in new['cases']:
        raise ValueError('Case is outside the frozen continuation')
    mode = getattr(args, 'mode', 'adaptive')
    if mode in sidecar['reused_modes']:
        raise ValueError('A reused original control must not be rerun in this continuation')
    # The immutable executor retains its provider-identity and secret-env checks.
    return runner.run(argparse.Namespace(protocol=Path(sidecar['new_protocol']), case=args.case,
                                         mode=mode, cpus=args.cpus))


def evaluate(args):
    import numpy as np
    import pandas as pd
    sidecar, new, old = verify(args.protocol)
    records = completed_origins(args.protocol, sidecar, new, old)
    root = args.protocol.resolve().parent
    if (root / 'comparison.json').exists():
        raise FileExistsError('Continuation comparison is immutable')
    with (root / 'evaluation_started.json').open('x') as lock:
        json.dump({'started_utc': now(), 'continuation_sha256': runner.digest(args.protocol),
                   'all_six_origin_receipts_verified': True}, lock)
    rows = []
    for case, info in new['cases'].items():
        meta = info['metadata']
        entry = {'case': case, 'metric': meta['metric'], 'evaluation_scope': new['case_evaluation_scope'][case], 'modes': {}}
        error = None
        try:
            train = pd.read_csv(Path(info['path']) / 'data/train.csv')
            with np.load(info['evaluator_path'], allow_pickle=False) as labels:
                truth, expected_ids = labels['y_true'], labels['row_ids'].astype(str)
        except Exception as exc:
            error = type(exc).__name__ + ': ' + str(exc)
        for mode in runner.MODES:
            record = records[(case, mode)]
            result = record['result']
            row = {'origin': record['origin'], 'outer_metrics': {}, 'error': error,
                   'passed_pre_outer': result['passed_pre_outer'], 'wall_seconds': result['wall_seconds'],
                   'llm_audit': result['llm_audit'], 'research_audit': result.get('research_audit'),
                   'failure_diagnostics': result.get('failure_diagnostics', {}),
                   'split_hash': result['report'].get('split_hash')}
            if error is None:
                try:
                    pred, test, _, outputs = runner.prediction_frame(Path(record['prediction_path']), info)
                    if not np.array_equal(test[meta['id_columns'][0]].astype(str), expected_ids):
                        raise ValueError('Evaluator IDs differ from frozen inputs')
                    row['outer_metrics'] = runner.metric_values(meta, truth, pred[outputs].to_numpy(), train, test)
                except Exception as exc:
                    row['error'] = type(exc).__name__ + ': ' + str(exc)
            row['passed'] = row['passed_pre_outer'] and row['error'] is None
            entry['modes'][mode] = row
            runner.write_json(root / 'evaluation_progress.json', {'completed_cases': rows, 'current_case': entry})
        off, adaptive, previous = [entry['modes'][m] for m in ('offline', 'adaptive', 'previous_offline')]
        entry['same_current_inner_split'] = off['split_hash'] is not None and off['split_hash'] == adaptive['split_hash']
        metric, sign = meta['metric'], -1 if meta['metric'] == 'rmse' else 1
        for left, right, title in ((adaptive, off, 'adaptive_vs_offline'), (off, previous, 'offline_vs_previous'),
                                   (adaptive, previous, 'adaptive_vs_previous')):
            if metric in left['outer_metrics'] and metric in right['outer_metrics']:
                entry[title + '_utility_gain'] = sign * (left['outer_metrics'][metric] - right['outer_metrics'][metric])
        rows.append(entry)
    gates = {'all_origin_runs_passed': all(v['passed'] for r in rows for v in r['modes'].values()),
             'same_current_inner_splits': all(r['same_current_inner_split'] for r in rows),
             'all_six_origin_receipts_verified_before_labels': True}
    output = {'continuation_sha256': runner.digest(args.protocol), 'previous_protocol_sha256': sidecar['previous_protocol_sha256'],
        'new_protocol_sha256': sidecar['new_protocol_sha256'], 'previous_provider': sidecar['previous_provider'],
        'new_provider': sidecar['new_provider'], 'controls_reused_with_original_origins': True,
        'source_archive_changed': sidecar['source_archive_changed'], 'archive_override': sidecar['archive_override'],
        'previous_protocol_completion_claimed': False, 'cases': rows, 'gates': gates, 'passed': all(gates.values()),
        'quality_gain_required': False, 'evaluation_scope': new['evaluation_scope'],
        'limitations': sidecar['limitations'] + new['limitations']}
    runner.write_json(root / 'comparison.json', output)
    print(json.dumps({'comparison': str(root / 'comparison.json'), 'passed': output['passed'], 'gates': gates}))
    return 0 if output['passed'] else 1


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    p = sub.add_parser('freeze')
    p.add_argument('--previous-protocol', type=Path, required=True)
    p.add_argument('--output-root', type=Path, required=True)
    p.add_argument('--archive', type=Path, help='Explicit new current release; reuse only previous-version controls')
    for command in ('run', 'evaluate', 'validate'):
        p = sub.add_parser(command)
        p.add_argument('--protocol', type=Path, required=True, help='Path to continuation.json, not the adaptive executor protocol')
        if command == 'run':
            p.add_argument('--case', required=True)
            p.add_argument('--cpus', default='8-11')
            p.add_argument('--mode', choices=['offline', 'adaptive'], default='adaptive')
    args = parser.parse_args(argv)
    if args.command == 'validate':
        verify(args.protocol)
        print(json.dumps({'valid': True, 'outer_labels_opened': False}))
        return 0
    return {'freeze': freeze, 'run': run, 'evaluate': evaluate}[args.command](args)


if __name__ == '__main__':
    try:
        raise SystemExit(main())
    except Exception as exc:
        clean = runner.redactor([__import__('os').environ.get('OPENAI_API_KEY', '')])
        print(clean(json.dumps({'error': type(exc).__name__, 'message': str(exc)})), file=sys.stderr)
        raise SystemExit(2)
