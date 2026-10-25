#!/usr/bin/env python3
"""Freeze a reviewed source archive, then explicitly launch one synthetic smoke.

No model/API work happens in freeze or verify. run is one-shot and never retries.
The private provider ENV map is read only by run and never written or printed.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import importlib.util
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import threading
import time
import urllib.parse
import zipfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
INPUT_NAMES = ('task.md', 'train.csv', 'test.csv', 'data_dictionary.csv', 'sample_submission.csv')
CAP_NAMES = ('FRANKEN_MAX_SECONDARY_FITS',
             'FRANKEN_LLM_MAX_CALLS', 'FRANKEN_LLM_MAX_TOKENS')
PRIVATE_ENV_NAMES = {'OPENAI_API_KEY', 'OPENAI_MODEL', 'OPENAI_BASE_URL', 'FRANKEN_LLM_PROVIDER_HEADERS'}
SETTINGS = {'FRANKEN_BUDGET_MODE': 'time', 'FRANKEN_LLM_EXECUTION': 'sync',
    'FRANKEN_SECONDS': '1200', 'FRANKEN_MAX_TRIALS': '10', 'FRANKEN_THREADS': '8', 'FRANKEN_MEMORY_MB': '32768',
    'FRANKEN_REFIT': '1', 'FRANKEN_TRIAL_SECONDS': '30', 'FRANKEN_LLM': '1',
    'FRANKEN_LLM_LOOP': 'adaptive', 'FRANKEN_LLM_FEATURES': '1', 'FRANKEN_LLM_TOOLKIT': '1',
    'FRANKEN_SEED': '20261022', 'FRANKEN_POLICY': 'portfolio',
    'FRANKEN_LLM_API_FORMAT': 'chat_completions', 'FRANKEN_LLM_THINKING': 'default',
    'OMP_NUM_THREADS': '8', 'OPENBLAS_NUM_THREADS': '8', 'MKL_NUM_THREADS': '8',
    'NUMEXPR_NUM_THREADS': '8', 'VECLIB_MAXIMUM_THREADS': '8',
    'PYTHONDONTWRITEBYTECODE': '1', 'PYTHONUNBUFFERED': '1', 'PYTHONNOUSERSITE': '1'}


def now():
    return datetime.now(timezone.utc).isoformat()


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text())


def write_new(path, value):
    with Path(path).open('x', encoding='utf-8') as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, sort_keys=True)
        stream.write('\n')


def versions():
    found = {}
    for name in ('numpy', 'pandas', 'scikit-learn', 'catboost', 'lightgbm', 'xgboost',
                 'openai', 'psutil', 'threadpoolctl'):
        try:
            found[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            found[name] = None
    return {'python': sys.version, 'python_executable': sys.executable,
            'python_binary_sha256': sha(Path(sys.executable).resolve()), 'distributions': found}


def builder():
    spec = importlib.util.spec_from_file_location('smoke_submission_builder', ROOT / 'scripts/build_submission.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def check_plan():
    plan = read_json(HERE / 'run_plan.json')
    if plan['environment'] != SETTINGS or tuple(plan['unset_caps']) != CAP_NAMES:
        raise ValueError('Draft settings differ from launcher')
    for name, expected in plan['input_sha256'].items():
        if name not in INPUT_NAMES or sha(HERE / name) != expected:
            raise ValueError('Synthetic input hash mismatch: ' + name)
    if set(plan['input_sha256']) != set(INPUT_NAMES):
        raise ValueError('Incomplete synthetic inputs')
    return plan


def freeze(archive, expected_sha):
    plan = check_plan()
    archive = archive.resolve()
    if sha(archive) != expected_sha:
        raise ValueError('Requested archive SHA mismatch')
    build = builder()
    files = build.collect_sources(ROOT)
    build.verify_archive(archive, files, build.MAX_ZIP_BYTES)
    runtime = HERE / 'runtime'
    runtime.mkdir(exist_ok=False)
    for name, contents in files.items():
        (runtime / name).write_bytes(contents)
    manifest = {'schema_version': 1, 'state': 'source_frozen_not_launched', 'created_utc': now(),
        'archive_path': str(archive), 'archive_sha256': expected_sha,
        'source_files': {name: hashlib.sha256(data).hexdigest() for name, data in files.items()},
        'plan_sha256': sha(HERE / 'run_plan.json'), 'launcher_sha256': sha(__file__),
        'builder_sha256': sha(ROOT / 'scripts/build_submission.py'), 'versions': versions(),
        'input_sha256': plan['input_sha256'], 'credentials_read': False,
        'source_scope': 'Only exact src modules and unchanged official requirements.txt',
        'limitation': 'Distribution versions and source hashes recorded; no full installed-runtime content seal'}
    write_new(HERE / 'source_freeze.json', manifest)
    return manifest


def verify():
    plan = check_plan()
    frozen = read_json(HERE / 'source_freeze.json')
    for name, expected in [('run_plan.json', frozen['plan_sha256']),
                            ('launch_smoke.py', frozen['launcher_sha256'])]:
        if sha(HERE / name) != expected:
            raise ValueError('Frozen launcher/plan changed: ' + name)
    if sha(frozen['archive_path']) != frozen['archive_sha256']:
        raise ValueError('Frozen archive changed')
    if versions() != frozen['versions']:
        raise ValueError('Python/distribution versions changed')
    files = {name: (HERE / 'runtime' / name).read_bytes() for name in frozen['source_files']}
    if any(hashlib.sha256(data).hexdigest() != frozen['source_files'][name] for name, data in files.items()):
        raise ValueError('Extracted runtime changed')
    with zipfile.ZipFile(frozen['archive_path']) as archive:
        if sorted(archive.namelist()) != sorted(files):
            raise ValueError('Frozen ZIP members changed')
        if any(archive.read(name) != data for name, data in files.items()):
            raise ValueError('Extracted runtime differs from archive')
    return plan, frozen


def child_environment(inherited, credentials, cache_directory):
    if not isinstance(credentials, dict) or not set(credentials) <= PRIVATE_ENV_NAMES:
        raise ValueError('Credentials file must contain only the documented provider ENV map')
    if any(not isinstance(value, str) or '\n' in value or '\r' in value for value in credentials.values()):
        raise ValueError('Provider settings must be single-line strings')
    if not all(credentials.get(name, '').strip() for name in ('OPENAI_API_KEY', 'OPENAI_MODEL', 'OPENAI_BASE_URL')):
        raise ValueError('Incomplete provider ENV map')
    if credentials['OPENAI_MODEL'] != 'mimo-v2.6-flash':
        raise ValueError('Provider model differs from predeclared cheap smoke model')
    url = urllib.parse.urlsplit(credentials['OPENAI_BASE_URL'])
    if url.scheme != 'https' or not url.hostname or url.username or url.password or url.query or url.fragment:
        raise ValueError('Provider base URL must be a public HTTPS endpoint without embedded credentials')
    if credentials.get('FRANKEN_LLM_PROVIDER_HEADERS', 'none') not in {'none', 'opencode_go'}:
        raise ValueError('Unsupported provider header profile')
    # Start from a small OS allowlist: inherited API keys, agent settings, model
    # budgets and PYTHONPATH cannot silently change this time-budget experiment.
    allowed = {'PATH', 'HOME', 'USER', 'LOGNAME', 'LANG', 'LC_ALL', 'TMPDIR',
               'SYSTEMROOT', 'SSL_CERT_FILE', 'SSL_CERT_DIR', 'HTTP_PROXY', 'HTTPS_PROXY',
               'ALL_PROXY', 'NO_PROXY', 'http_proxy', 'https_proxy', 'all_proxy', 'no_proxy'}
    env = {key: value for key, value in inherited.items() if key in allowed}
    env.update(SETTINGS)
    env.update(credentials)
    env['PYTHONPYCACHEPREFIX'] = str(cache_directory)
    env['PYTHONPATH'] = str(HERE / 'runtime')
    assert not set(CAP_NAMES) & env.keys()
    return env


def redact(text, key):
    if key:
        text = text.replace(key, '[REDACTED]')
    text = re.sub(r'(?i)(Bearer\s+)[A-Za-z0-9._~+/=-]+', r'\1[REDACTED]', text)
    return re.sub(r'\bsk-[A-Za-z0-9_-]{8,}\b', '[REDACTED]', text)


def run(credentials_file):
    started = time.monotonic()
    plan, frozen = verify()
    credentials = read_json(credentials_file)
    env = child_environment(os.environ, credentials, HERE / 'fresh_pycache')
    key = credentials['OPENAI_API_KEY']
    if (HERE / 'launch_receipt.json').exists():
        raise ValueError('An attempt already completed; automatic reruns are forbidden')
    public_provider = {name: env.get(name) for name in ('OPENAI_MODEL', 'OPENAI_BASE_URL', 'FRANKEN_LLM_PROVIDER_HEADERS')}
    write_new(HERE / 'attempt_started.json', {'started_utc': now(), 'pid': os.getpid(),
        'source_freeze_sha256': sha(HERE / 'source_freeze.json'), 'archive_sha256': frozen['archive_sha256'],
        'environment': SETTINGS, 'unset_caps': CAP_NAMES, 'provider': public_provider,
        'credentials_saved': False, 'quality_comparison': False})
    sys.path.insert(0, str(HERE / 'runtime'))
    from frankenml_sandbox import _process_tree, _proc_self_pid, _stop_processes
    supervisor_pid = _proc_self_pid()
    command = [sys.executable, '-u', str(HERE / 'runtime/solution.py'), str(HERE / 'task.md')]
    proc = None
    reader = None
    capture_errors = []
    observed = set()
    stop_reason = None
    error = None
    peak_mb = 0.
    interrupted = []
    old_signals = {}
    for sig in (signal.SIGTERM, signal.SIGINT):
        old_signals[sig] = signal.signal(sig, lambda signum, frame: interrupted.append(signum))
    try:
        if time.monotonic() - started >= plan['watchdog_seconds'] - 2:
            raise TimeoutError('Watchdog allowance exhausted before child startup')
        proc = subprocess.Popen(command, cwd=HERE / 'runtime', env=env, start_new_session=True,
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                                encoding='utf-8', errors='replace')

        def capture():
            try:
                with (HERE / 'launch.log').open('x', encoding='utf-8') as log:
                    for line in proc.stdout:
                        log.write(redact(line, key))
                        log.flush()
            except Exception as exc:
                capture_errors.append({'type': type(exc).__name__, 'message': redact(str(exc), key)[:500]})

        reader = threading.Thread(target=capture, daemon=True)
        reader.start()
        while proc.poll() is None:
            rss, descendants = _process_tree(supervisor_pid)
            observed |= descendants
            peak_mb = max(peak_mb, rss / 1024**2)
            if interrupted:
                stop_reason = 'external_signal'
            elif time.monotonic() - started >= plan['watchdog_seconds'] - 2:
                stop_reason = 'external_watchdog'
            elif peak_mb > 32768:
                stop_reason = 'external_memory_limit'
            if stop_reason:
                break
            time.sleep(.2)
    except Exception as exc:
        error = {'type': type(exc).__name__, 'message': redact(str(exc), key)[:1500]}
        stop_reason = 'launcher_error'
    finally:
        if proc is not None and proc.poll() is None:
            _stop_processes(proc, observed - {supervisor_pid}, grace_seconds=.5)
        if reader:
            reader.join(timeout=.5)
        for sig, old in old_signals.items():
            signal.signal(sig, old)
    runtime = read_json(HERE / 'frankenml_runtime.json') if (HERE / 'frankenml_runtime.json').is_file() else None
    report = read_json(HERE / 'frankenml_report.json') if (HERE / 'frankenml_report.json').is_file() else None
    receipt = {'completed_utc': now(), 'returncode': proc.returncode if proc else None,
        'wall_seconds': time.monotonic() - started, 'watchdog_seconds': plan['watchdog_seconds'],
        'launcher_stop_reason': stop_reason, 'error': error, 'peak_launcher_tree_rss_mb': peak_mb,
        'log_reader_finished': not reader or not reader.is_alive(), 'log_capture_errors': capture_errors,
        'runtime_status': (runtime or {}).get('status'),
        'runtime': runtime, 'report_sha256': sha(HERE / 'frankenml_report.json') if report else None,
        'llm_usage': (report or {}).get('llm_usage'), 'budget_control': (report or {}).get('budget_control'),
        'source_freeze_sha256': sha(HERE / 'source_freeze.json'), 'archive_sha256': frozen['archive_sha256'],
        'runtime_source_sha256_after': {name: sha(HERE / 'runtime' / name) for name in frozen['source_files']},
        'input_sha256_after': {name: sha(HERE / name) for name in INPUT_NAMES},
        'submission_sha256': sha(HERE / 'submission.csv') if (HERE / 'submission.csv').is_file() else None,
        'credentials_saved': False, 'quality_comparison': False, 'outer_evaluation_performed': False}
    receipt['passed_runtime'] = (proc is not None and proc.returncode == 0 and stop_reason is None
        and (runtime or {}).get('submission_verified') is True
        and receipt['log_reader_finished'] and not capture_errors
        and receipt['input_sha256_after'] == frozen['input_sha256']
        and receipt['runtime_source_sha256_after'] == frozen['source_files'])
    write_new(HERE / 'launch_receipt.json', receipt)
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    freezing = commands.add_parser('freeze')
    freezing.add_argument('--archive', type=Path, required=True)
    freezing.add_argument('--archive-sha256', required=True)
    commands.add_parser('verify')
    launching = commands.add_parser('run')
    launching.add_argument('--credentials-env-file', type=Path, required=True)
    args = parser.parse_args()
    if args.command == 'freeze':
        result = freeze(args.archive, args.archive_sha256)
        print(json.dumps({'state': result['state'], 'archive_sha256': result['archive_sha256']}))
    elif args.command == 'verify':
        _, result = verify()
        print(json.dumps({'verified': True, 'archive_sha256': result['archive_sha256']}))
    else:
        result = run(args.credentials_env_file)
        print(json.dumps({key: result[key] for key in ('returncode', 'wall_seconds', 'passed_runtime', 'launcher_stop_reason')}))
        return 0 if result['passed_runtime'] else 1
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
