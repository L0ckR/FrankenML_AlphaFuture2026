#!/usr/bin/env python3
"""Run two fixed train-only studies after the hourly comparison releases the host."""
from __future__ import annotations
import argparse
import fcntl
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
from datetime import datetime, timezone


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1048576), b''):
            h.update(block)
    return h.hexdigest()


def utc():
    return datetime.now(timezone.utc).isoformat()


def save(path, value):
    with Path(path).open('x') as stream:
        json.dump(value, stream, indent=2)
        stream.write('\n')


def identity(pid):
    try:
        fields = Path(f'/proc/{pid}/stat').read_text().rsplit(')', 1)[1].split()
        return None if fields[0] == 'Z' else {'pid': int(pid), 'start_ticks': fields[19]}
    except (FileNotFoundError, ProcessLookupError):
        return None


def namespace():
    return {'pid_namespace': os.readlink('/proc/self/ns/pid'),
            'boot_id': Path('/proc/sys/kernel/random/boot_id').read_text().strip(),
            'pid1_comm': Path('/proc/1/comm').read_text().strip()}


def validate(protocol):
    plan = read(protocol)
    if namespace() != plan['host_namespace']:
        raise ValueError('Host namespace/boot changed; automatic restart forbidden')
    for path, digest in plan['file_sha256'].items():
        if sha(path) != digest:
            raise ValueError('Frozen study input changed: ' + path)
    inventory = read(plan['torch_runtime_inventory'])
    for relative, item in inventory['files'].items():
        path = Path(inventory['root']) / relative
        if path.stat().st_size != item['size'] or sha(path) != item['sha256']:
            raise ValueError('Isolated Torch runtime changed: ' + relative)
    prior = read(plan['prior_protocol'])
    if sha(plan['prior_protocol']) != plan['prior_plan_sha256']:
        raise ValueError('Preceding comparison changed')
    if prior['host_namespace'] != namespace() or prior['attempt_count'] != 8:
        raise ValueError('Incorrect preceding comparison')
    if len(plan['jobs']) != 2 or len({j['name'] for j in plan['jobs']}) != 2:
        raise ValueError('Exactly two distinct studies required')
    cpus = [cpu for job in plan['jobs'] for cpu in job['cpus']]
    if len(cpus) != len(set(cpus)) or not set(cpus) <= os.sched_getaffinity(0):
        raise ValueError('Research CPU pools overlap or are unavailable')
    return plan


def preceding_ready(plan):
    # This helper reads process identities and terminal receipts, never metrics.
    spec = importlib.util.spec_from_file_location('_frozen_queue', plan['prior_queue_helper'])
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.prior_ready(Path(plan['prior_protocol']))


def environment(plan):
    result = {k: os.environ[k] for k in ('PATH', 'HOME', 'LANG', 'LC_ALL', 'LD_LIBRARY_PATH', 'TMPDIR') if k in os.environ}
    result.update(PYTHONPATH=plan['pythonpath'], PYTHONDONTWRITEBYTECODE='1',
                  PYTHONNOUSERSITE='1', CUDA_VISIBLE_DEVICES='', HF_HUB_OFFLINE='1',
                  TRANSFORMERS_OFFLINE='1', OMP_NUM_THREADS='8', OPENBLAS_NUM_THREADS='8',
                  MKL_NUM_THREADS='8', NUMEXPR_NUM_THREADS='8')
    result['PYTHONPYCACHEPREFIX'] = plan.get('bytecode_cache', '/tmp/frankenml_research_empty_pycache')
    return result


def stop(process):
    if process.poll() is None:
        import psutil
        # Benchmark workers may create their own sessions. Kill the whole
        # descendant tree as well as the parent process group on a hard limit.
        try:
            descendants = psutil.Process(process.pid).children(recursive=True)
        except psutil.NoSuchProcess:
            descendants = []
        for child in reversed(descendants):
            try:
                child.terminate()
            except psutil.NoSuchProcess:
                pass
        try:
            os.killpg(process.pid, signal.SIGTERM)
            process.wait(timeout=8)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
            process.wait()
        except ProcessLookupError:
            pass
        _, remaining = psutil.wait_procs(descendants, timeout=2)
        for child in remaining:
            try:
                child.kill()
            except psutil.NoSuchProcess:
                pass


def perform(plan, root):
    import psutil
    active = {}
    for job in plan['jobs']:
        output = root / job['name']
        output.mkdir(exist_ok=False)
        # A tiny chained-command driver avoids shell interpolation entirely.
        command = [sys.executable, str(Path(__file__).resolve()), 'job', '--protocol', str(root/'research_plan.json'), '--name', job['name']]
        log = (output/'supervisor.log').open('xb')
        process = subprocess.Popen(command, cwd=plan['repository'], env=environment(plan),
                                   stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                                   start_new_session=True)
        log.close()
        record = {'job': job, 'process': identity(process.pid), 'started_utc': utc()}
        save(output/'launch.json', record)
        active[job['name']] = (process, time.monotonic(), job, output, 0., {})
    while active:
        for name, (process, started, job, output, peak, observed_children) in list(active.items()):
            reason = None
            elapsed = time.monotonic() - started
            if process.poll() is None:
                try:
                    tree = [psutil.Process(process.pid)]
                    tree += tree[0].children(recursive=True)
                    for child in tree[1:]:
                        observed_children[(child.pid, child.create_time())] = child
                    rss = sum(p.memory_info().rss for p in tree if p.is_running()) / 1048576
                    peak = max(peak, rss)
                except (psutil.NoSuchProcess, psutil.AccessDenied):
                    pass
                if elapsed > job['wall_seconds']:
                    reason = 'wall_budget_exceeded'
                elif peak > job['memory_mb']:
                    reason = 'aggregate_rss_budget_exceeded'
                if reason:
                    stop(process)
            if process.poll() is not None:
                # psutil Process guards against PID reuse. Retain identities
                # across samples so an orphan is still cleaned after reparenting.
                survivors = [child for child in observed_children.values() if child.is_running()]
                for child in survivors:
                    try:
                        child.terminate()
                    except psutil.NoSuchProcess:
                        pass
                _, remaining = psutil.wait_procs(survivors, timeout=2)
                for child in remaining:
                    try:
                        child.kill()
                    except psutil.NoSuchProcess:
                        pass
                save(output/'terminal_receipt.json', {'completed': True, 'started_utc': read(output/'launch.json')['started_utc'],
                    'finished_utc': utc(), 'returncode': process.returncode, 'seconds': elapsed,
                    'peak_aggregate_rss_mb': peak, 'resource_error': reason,
                    'observed_descendants_cleaned_on_exit': len(survivors), 'automatic_retry': False})
                del active[name]
            else:
                active[name] = (process, started, job, output, peak, observed_children)
        if active:
            time.sleep(2)
    save(root/'research_completed.json', {'completed_utc': utc(), 'studies': [j['name'] for j in plan['jobs']],
        'all_terminal': True, 'automatic_retry': False})


def job_run(protocol, name):
    plan = validate(protocol)
    job = next(j for j in plan['jobs'] if j['name'] == name)
    os.sched_setaffinity(0, job['cpus'])
    for number, command in enumerate(job['commands']):
        output = Path(protocol).parent / name
        save(output/f'command_{number:02d}_started.json', {'command': command, 'started_utc': utc()})
        status = subprocess.run(command, cwd=plan['repository'], env=environment(plan)).returncode
        save(output/f'command_{number:02d}_finished.json', {'returncode': status, 'finished_utc': utc()})
        if status:
            return status
    return 0


def worker(protocol):
    root = Path(protocol).parent
    with (root/'.worker.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        registration = read(root/'queued_launch.json')
        if registration['process'] != identity(os.getpid()) or registration['protocol_sha256'] != sha(protocol):
            raise ValueError('Unregistered worker')
        plan = validate(protocol)
        save(root/'queue_wait_started.json', {'started_utc': utc(), 'process': identity(os.getpid()), 'outer_labels_read': False})
        try:
            while not preceding_ready(plan):
                if namespace() != plan['host_namespace']:
                    raise ValueError('Host changed while waiting')
                time.sleep(30)
            validate(protocol)
            import psutil
            required_mb = sum(job['memory_mb'] for job in plan['jobs']) + 2048
            if psutil.virtual_memory().available / 1048576 < required_mb:
                raise ValueError('Insufficient free RAM after predecessor; no automatic retry')
            save(root/'research_started.json', {'started_utc': utc(), 'preceding_eight_terminal_and_processes_exited': True})
            perform(plan, root)
        except Exception as exc:
            save(root/'queue_failed.json', {'failed_utc': utc(), 'type': type(exc).__name__, 'reason': str(exc)[:1000], 'automatic_retry': False})
            raise


def launch(protocol):
    plan = validate(protocol)
    root = Path(protocol).parent
    with (root/'.start.lock').open('a') as start:
        fcntl.flock(start, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if any((root/name).exists() for name in ('launch_intent.json', 'queued_launch.json', 'queue_failed.json')):
            raise ValueError('Already registered or interrupted; no duplicate or automatic retry')
        save(root/'launch_intent.json', {'utc': utc(), 'protocol_sha256': sha(protocol)})
        with (root/'.worker.lock').open('a') as worker_lock:
            fcntl.flock(worker_lock, fcntl.LOCK_EX)
            with (root/'queue.log').open('xb') as log:
                p = subprocess.Popen([sys.executable, str(Path(__file__).resolve()), 'worker', '--protocol', str(Path(protocol).resolve())],
                    cwd=plan['repository'], env=environment(plan), stdin=subprocess.DEVNULL,
                    stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            save(root/'queued_launch.json', {'process': identity(p.pid), 'protocol_sha256': sha(protocol),
                'created_utc': utc(), 'credentials_saved': False, 'automatic_retry': False})
    print(json.dumps({'queued': True, 'pid': p.pid, 'protocol': str(protocol)}))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('launch', 'worker', 'job'))
    parser.add_argument('--protocol', type=Path, required=True)
    parser.add_argument('--name')
    args = parser.parse_args()
    if args.mode == 'job':
        raise SystemExit(job_run(args.protocol, args.name))
    (launch if args.mode == 'launch' else worker)(args.protocol)
