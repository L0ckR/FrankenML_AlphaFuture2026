#!/usr/bin/env python3
"""Continue only the untouched suffix after a stopped v18 suite dispatcher.

This does not retry a run, change its frozen executor, or read outer labels.
Every existing case must have both verified receipts and form a completed prefix.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

import run_v18_full_budget as runner


def completed_prefix(path, plan, execution):
    root, completed, pending = path.parent, [], []
    for case in plan['cases']:
        directories = [root / 'runs' / mode / case for mode in runner.MODES]
        logs = [root / f'driver_{case}_{mode}.log' for mode in runner.MODES]
        if not any(p.exists() for p in directories + logs):
            pending.append(case)
            continue
        if pending:
            raise ValueError('Existing run after an untouched case violates manifest order')
        for mode, directory in zip(runner.MODES, directories):
            row = runner.origin_receipt(plan['executor_protocol'], execution, case, mode)
            expected = runner.harness_origin(path, plan, row, case, mode)
            if runner.executor.read_json(directory / 'harness_receipt.json') != expected:
                raise ValueError('Existing run has no valid completion receipt: ' + case + '/' + mode)
            launch = runner.executor.read_json(directory / 'launch.json')
            if any(launch.get(k) != v for k, v in {
                'settings': plan['settings'], 'cpus': runner.CPUS[mode], 'case': case, 'mode': mode,
                'protocol_sha256': plan['executor_protocol_sha256'],
                'archive_sha256': plan['archive_sha256']}.items()):
                raise ValueError('Existing launch differs from the frozen plan')
            completed.append({'case': case, 'mode': mode,
                'returncode': row['result'].get('returncode'),
                'source': 'verified_completed_prefix_not_repeated',
                'harness_receipt_sha256': runner.executor.digest(directory / 'harness_receipt.json')})
    return completed, pending


def resume(path):
    path = path.resolve()
    plan, execution = runner.verify(path)
    root = path.parent
    if (root / 'evaluation_started.json').exists() or (root / 'suite_finished.json').exists():
        raise ValueError('Finished or evaluated suites cannot be resumed')
    if runner.executor.provider_identity(require_key=True) != plan['provider']:
        raise ValueError('Provider differs from the frozen plan')
    if not (root / 'suite_interrupted.json').is_file():
        raise ValueError('Document the dispatcher interruption before resuming')
    outcomes, pending = completed_prefix(path, plan, execution)
    if not outcomes or not pending:
        raise ValueError('Continuation requires a completed prefix and an untouched suffix')
    receipt = {'started_utc': runner.executor.utc(), 'pid': os.getpid(),
        'plan_sha256': runner.executor.digest(path),
        'resumer_sha256': runner.executor.digest(__file__),
        'verified_completed_prefix': outcomes, 'pending_cases': pending,
        'source_archive_changed': False, 'settings_changed': False,
        'old_runs_repeated': False, 'outer_labels_opened': False}
    with (root / 'suite_resumed.json').open('x') as handle:
        json.dump(receipt, handle, indent=2); handle.write('\n')
    for case in pending:
        running = []
        for mode in runner.MODES:
            log = (root / f'driver_{case}_{mode}.log').open('x')
            command = [sys.executable, str(Path(runner.__file__).resolve()), 'run',
                '--protocol', str(path), '--case', case, '--mode', mode,
                '--cpus', runner.CPUS[mode]]
            process = subprocess.Popen(command, env=os.environ.copy(), stdout=log,
                                       stderr=subprocess.STDOUT)
            running.append((mode, process, log))
        for mode, process, log in running:
            code = process.wait()
            log.close()
            outcomes.append({'case': case, 'mode': mode, 'returncode': code,
                             'finished_utc': runner.executor.utc()})
            runner.executor.write_json(root / 'continuation_progress.json',
                                       {'completed': outcomes, 'outer_labels_opened': False})
        print(json.dumps({'case_pair_completed': case, 'outcomes': outcomes[-2:]}), flush=True)
    # Verify the original twelve-run barrier without evaluating any labels.
    runner.completed(path, plan, execution)
    runner.executor.write_json(root / 'continuation_finished.json',
        {'completed': outcomes, 'outer_labels_opened': False,
         'all_twelve_receipts_verified': True, 'finished_utc': runner.executor.utc()})
    return 0 if all(row['returncode'] == 0 for row in outcomes) else 1


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--protocol', required=True, type=Path)
    args = parser.parse_args()
    try:
        raise SystemExit(resume(args.protocol))
    except Exception as exc:
        clean = runner.executor.redactor([os.environ.get('OPENAI_API_KEY', '')])
        print(clean(json.dumps({'error': type(exc).__name__, 'message': str(exc)})), file=sys.stderr)
        raise SystemExit(2)
