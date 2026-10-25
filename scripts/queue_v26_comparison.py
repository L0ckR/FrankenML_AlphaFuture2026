#!/usr/bin/env python3
"""Start a frozen comparison only after the preceding sealed suite has exited.

The queue reads process/receipt metadata, never predictions or evaluator labels.
Credentials remain in the user's existing private file and are never copied.
"""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parents[1]
RUNNER = ROOT / 'scripts/run_v26_comparison.py'


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def utc():
    return datetime.now(timezone.utc).isoformat()


def identity(pid):
    try:
        values = Path(f'/proc/{pid}/stat').read_text().rsplit(')', 1)[1].split()
        return None if values[0] == 'Z' else {'pid': int(pid), 'start_ticks': values[19]}
    except (FileNotFoundError, ProcessLookupError):
        return None


def alive(process):
    return bool(process) and identity(process['pid']) == process


def write_new(path, value):
    with Path(path).open('x') as stream:
        json.dump(value, stream, indent=2)
        stream.write('\n')


def prior_ready(protocol):
    root = protocol.parent
    plan = read(protocol)
    launches = [read(p) for p in root.glob('detached_launch_*.json')]
    if not launches:
        raise ValueError('Preceding suite has no registered supervisor')
    if any(row['plan_sha256'] != sha(protocol) for row in launches):
        raise ValueError('Preceding supervisor belongs to another plan')
    jobs = [read(p) for p in (root / 'launch_records').glob('*.json') if '.intent.' not in p.name]
    if any(row.get('plan_sha256') != sha(protocol) or row.get('job') not in plan['schedule'] for row in jobs):
        raise ValueError('Preceding job process belongs to another declared plan')
    if any(alive(row.get('process')) for row in launches + jobs):
        return False
    marker = root / 'all_phase_completed.json'
    if not marker.is_file():
        raise ValueError('Preceding suite exited without a completed phase; no automatic retry')
    report = read(marker)
    if not report.get('all_phase_attempts_completed') or report.get('attempt_count') != len(plan['schedule']):
        raise ValueError('Preceding completion marker does not cover the declared suite')
    for job in plan['schedule']:
        receipt = read(root / 'runs' / job['arm'] / job['case'] / 'harness_receipt.json')
        if receipt.get('completed') is not True or receipt.get('job') != job or receipt.get('plan_sha256') != sha(protocol):
            raise ValueError('Preceding terminal receipt mismatch')
    return True


def queue(args):
    protocol = args.protocol.resolve()
    prior = args.prior.resolve()
    root = protocol.parent
    with (root / '.queue.lock').open('a') as lease:
        fcntl.flock(lease.fileno(), fcntl.LOCK_EX)
        record = read(root / 'queued_launch.json')
        if (record['plan_sha256'] != sha(protocol) or record['prior_plan_sha256'] != sha(prior)
                or record['runner_sha256'] != sha(RUNNER)
                or record['queue_source_sha256'] != sha(Path(__file__))):
            raise ValueError('Frozen queue input changed')
        if record.get('process') != identity(os.getpid()):
            raise ValueError('Only the registered queue worker may start this comparison')
        if any((root / name).exists() for name in
               ('queue_completed.json', 'queue_failed.json', 'queue_attempt_started.json')):
            raise ValueError('Queue already attempted or terminated; no automatic retry')
        try:
            while not prior_ready(prior):
                time.sleep(30)
            write_new(root / 'queue_attempt_started.json', {'started_utc': utc(),
                'plan_sha256': sha(protocol), 'process': identity(os.getpid()), 'automatic_retry': False})
            result = subprocess.run([sys.executable, str(RUNNER), 'launch', '--protocol', str(protocol),
                '--credentials-env-file', str(args.credentials_env_file.resolve())], cwd=ROOT,
                capture_output=True, text=True, timeout=180)
            # Keep only output digests: arbitrary child output is not trusted
            # to be free of credential strings or tracebacks containing them.
            write_new(root / 'queue_launcher_result.json', {'returncode': result.returncode,
                'stdout_sha256': hashlib.sha256(result.stdout.encode()).hexdigest(),
                'stderr_sha256': hashlib.sha256(result.stderr.encode()).hexdigest(),
                'stdout_bytes': len(result.stdout.encode()), 'stderr_bytes': len(result.stderr.encode())})
            if result.returncode:
                raise RuntimeError('Comparison launcher failed; inspect registered launch metadata; no automatic retry')
            write_new(root / 'queue_completed.json', {'completed_utc': utc(), 'plan_sha256': sha(protocol),
                'prior_plan_sha256': sha(prior), 'comparison_launched': True,
                'prior_finished_before_launch': True, 'outer_labels_read': False})
        except Exception as exc:
            write_new(root / 'queue_failed.json', {'failed_utc': utc(), 'error_type': type(exc).__name__,
                'reason': 'Queue prerequisite or launcher failed; inspect immutable process and receipt metadata',
                'comparison_launched': None, 'automatic_retry': False,
                'launch_state_requires_inspection': True})
            raise RuntimeError('Queue failed; inspect metadata; no automatic retry') from None


def launch(args):
    root = args.protocol.resolve().parent
    for path in (args.protocol, args.prior, args.credentials_env_file, RUNNER):
        if not path.is_file():
            raise ValueError('Missing queue prerequisite: ' + str(path))
    if (root / 'queued_launch.json').exists():
        raise ValueError('Queue already registered; no duplicate launch')
    command = [sys.executable, str(Path(__file__).resolve()), 'worker', '--protocol', str(args.protocol.resolve()),
        '--prior', str(args.prior.resolve()), '--credentials-env-file', str(args.credentials_env_file.resolve())]
    with (root / '.queue_start.lock').open('a') as lease:
        fcntl.flock(lease.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        # Worker waits on this lock before reading the complete startup record.
        with (root / '.queue.lock').open('a') as worker_lease:
            fcntl.flock(worker_lease.fileno(), fcntl.LOCK_EX)
            with (root / 'queue.log').open('xb') as log:
                process = subprocess.Popen(command, cwd=ROOT, start_new_session=True,
                    stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)
            write_new(root / 'queued_launch.json', {'queued_utc': utc(), 'process': identity(process.pid),
                'plan_sha256': sha(args.protocol), 'prior_plan_sha256': sha(args.prior),
                'runner_sha256': sha(RUNNER), 'queue_source_sha256': sha(Path(__file__)),
                'prior_protocol': str(args.prior.resolve()), 'credentials_saved': False,
                'outer_labels_read': False, 'automatic_retry': False})
    print(json.dumps({'queued': True, 'pid': process.pid, 'protocol': str(args.protocol.resolve())}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=['launch', 'worker'])
    parser.add_argument('--protocol', type=Path, required=True)
    parser.add_argument('--prior', type=Path, required=True)
    parser.add_argument('--credentials-env-file', type=Path, required=True)
    args = parser.parse_args()
    (launch if args.mode == 'launch' else queue)(args)


if __name__ == '__main__':
    main()
