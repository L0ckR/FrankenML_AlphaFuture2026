"""Exact archived-source technical smoke; synthetic data, no API/quality scoring."""
from __future__ import annotations

import ast
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import signal
import stat
import subprocess
import sys
import time
import zipfile

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent
ARCHIVE = OUT.parent / 'candidate_v25_rev2_context64k_flat.zip'
EXPECTED = '014cc23f80b512a08aac0c7abea0a5bb707664768ef9624601307cd71b5c4b16'
RECEIPT = OUT / 'verification.json'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    assert not RECEIPT.exists(), 'Verification receipt is exclusive'
    evidence = {'schema_version': 1, 'archive': str(ARCHIVE),
        'archive_sha256': sha(ARCHIVE), 'expected_archive_sha256': EXPECTED,
        'started_utc': datetime.now(timezone.utc).isoformat(),
        'scope': 'Offline technical verification, not LLM or predictive-quality evaluation',
        'api_calls': 0, 'outer_labels_read': False, 'quality_scores_computed': False,
        'commands': [], 'attempts': [], 'checks': {}, 'passed': False}
    started = time.monotonic()
    try:
        assert evidence['archive_sha256'] == EXPECTED, 'Archive SHA mismatch'
        flat = OUT / 'flat'
        flat.mkdir(exist_ok=False)
        with zipfile.ZipFile(ARCHIVE) as archive:
            members = archive.infolist()
            names = [row.filename for row in members]
            assert len(names) == len(set(names))
            assert archive.testzip() is None
            assert all(not row.is_dir() and '/' not in row.filename and '\\' not in row.filename
                       and not stat.S_ISLNK(row.external_attr >> 16) for row in members)
            py = sorted(name for name in names if name.endswith('.py'))
            assert len(py) == 47 and set(names) == set(py) | {'requirements.txt'}
            release = {name: archive.read(name) for name in names}
            assert release['requirements.txt'] == (ROOT / 'official/requirements.txt').read_bytes()
            for name in py:
                ast.parse(release[name], filename=name)
            archive.extractall(flat)
        evidence['root_python_files'] = 47
        evidence['root_files'] = len(names)
        evidence['requirements_sha256'] = sha(ROOT / 'official/requirements.txt')
        evidence['member_sha256'] = {name: hashlib.sha256(data).hexdigest() for name, data in release.items()}
        evidence['checks'].update(sha_matches=True, flat_unique_regular_files=True, crc=True,
                                  python_syntax=True, original_requirements_byte_exact=True)
        base_env = {key: os.environ[key] for key in ('PATH', 'LANG', 'LC_ALL', 'LD_LIBRARY_PATH') if key in os.environ}
        base_env.update(OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1',
                        NUMEXPR_NUM_THREADS='1', PYTHONDONTWRITEBYTECODE='1',
                        PYTHONPYCACHEPREFIX=str(OUT / 'empty_pycache'))

        def run(command, cwd, name, env=None, timeout=60):
            stamp = time.monotonic()
            log = OUT / (name + '.log')
            with log.open('x') as output:
                process = subprocess.Popen(command, cwd=cwd, env=env or base_env,
                    stdout=output, stderr=subprocess.STDOUT, start_new_session=True)
                timed_out = False
                try:
                    returncode = process.wait(timeout=timeout)
                except subprocess.TimeoutExpired:
                    timed_out = True
                    os.killpg(process.pid, signal.SIGTERM)
                    try:
                        returncode = process.wait(timeout=10)
                    except subprocess.TimeoutExpired:
                        os.killpg(process.pid, signal.SIGKILL)
                        returncode = process.wait(timeout=10)
            receipt = {'argv': command, 'cwd': str(cwd), 'log': str(log),
                'returncode': returncode, 'timed_out': timed_out,
                'elapsed_seconds': time.monotonic() - stamp, 'log_sha256': sha(log)}
            evidence['commands'].append(receipt)
            assert not timed_out and returncode == 0, f'{name} failed; inspect {log}'
            return receipt

        imports = '''import importlib,json,pathlib
paths=sorted(pathlib.Path('.').glob('*.py'))
for path in paths:
    module=importlib.import_module(path.stem)
    assert pathlib.Path(module.__file__).resolve()==path.resolve()
from frankenml_config import Config
from frankenml_context_budget import ContextBudget
c=Config.from_env(); b=ContextBudget.from_env()
assert (c.threads,c.memory_mb,c.seconds,c.llm,c.llm_execution)==(8,32768,10620,True,'sync')
assert (b.window_tokens,b.reply_reserve_tokens)==(65536,8192)
print(json.dumps({'imported_modules':len(paths),'threads':c.threads,'memory_mb':c.memory_mb,'seconds':c.seconds,'llm':c.llm,'llm_execution':c.llm_execution,'budget_mode':c.budget_mode,'screening':c.screening,'context_tokens':b.window_tokens,'reply_reserve_tokens':b.reply_reserve_tokens}))
'''
        run([sys.executable, '-c', imports], flat, 'imports_defaults')
        evidence['defaults'] = json.loads((OUT / 'imports_defaults.log').read_text().splitlines()[-1])
        evidence['checks']['all_47_imports_and_defaults'] = True

        counter = '''import json,sys
blocked=[]
def deny(event,args):
    if event.startswith('socket.'):
        blocked.append(event)
        raise RuntimeError('Network is blocked in this stdlib-only verification')
sys.addaudithook(deny)
from frankenml_qwen_tokens import count_text,count_details,metadata
from frankenml_context_budget import ContextBudget
assert sys.flags.no_site and 'site' not in sys.modules
assert count_text(' x')==1 and count_text('中')==1
detail=count_details('Проверка: e\\u0301, 中, 🙂')
policy=ContextBudget(); content=' x'*56319+'中'
assert policy.assess('',content)['total_budgeted_tokens']==65536
assert policy.assess('',content)['fits']
assert not policy.assess('',content+' x')['fits']
assert not any(name.split('.')[0] in {'numpy','pandas','torch','tokenizers','transformers','tiktoken','openai','httpx','requests'} for name in sys.modules)
import socket
try: socket.socket()
except RuntimeError: pass
else: raise AssertionError('Network block inactive')
assert blocked
print(json.dumps({'python_no_site':bool(sys.flags.no_site),'network_block_verified':True,'runtime_downloads':False,'count_details':detail,'metadata':metadata(),'boundary_65536_pass':True,'boundary_65537_rejected':True},ensure_ascii=False))
'''
        run([sys.executable, '-S', '-c', counter], flat, 'stdlib_counter_network_blocked')
        evidence['counter'] = json.loads((OUT / 'stdlib_counter_network_blocked.log').read_text().splitlines()[-1])
        evidence['checks']['stdlib_offline_counter'] = True

        spec = importlib.util.spec_from_file_location('synthetic_tasks', ROOT / 'scripts/check_generic_tasks.py')
        generic = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(generic)
        evidence['synthetic_generator_sha256'] = sha(ROOT / 'scripts/check_generic_tasks.py')
        import numpy as np
        import pandas as pd
        for name, train, test, unused_synthetic_truth, metric in generic.generate_cases():
            del unused_synthetic_truth  # Never score or export held-out targets.
            if name == 'repeated_temporal':
                continue
            work = OUT / ('entrypoint_' + name)
            generic.prepare(work, train, test, metric, release)
            launch_env = dict(base_env, FRANKEN_LLM='0', FRANKEN_SECONDS='45',
                FRANKEN_MAX_TRIALS='3', FRANKEN_TRIAL_SECONDS='8', FRANKEN_REFIT='1',
                FRANKEN_THREADS='1', FRANKEN_SEED='2026')
            command = ['taskset', '-c', '15', 'nice', '-n', '19', sys.executable, '-u', 'solution.py', 'task.md']
            executed = run(command, work, name, env=launch_env, timeout=65)
            runtime = json.loads((work / 'frankenml_runtime.json').read_text())
            report = json.loads((work / 'frankenml_report.json').read_text())
            submission = pd.read_csv(work / 'submission.csv', dtype={'sample_key': str})
            values = submission['outcome'].to_numpy(dtype=float)
            checks = {'submission_verified': runtime.get('submission_verified') is True,
                'full_refit_complete': runtime.get('submission_provenance', {}).get('full_refit_complete') is True,
                'real_training_succeeded': runtime.get('training', {}).get('trials_successful', 0) >= 1,
                'at_most_three_primary_trials': 1 <= report.get('trials_attempted', 0) <= 3,
                'llm_disabled': report.get('llm_enabled') is False,
                'schema_and_order': list(submission.columns) == ['sample_key', 'outcome'] and submission['sample_key'].tolist() == test['sample_key'].tolist(),
                'finite_predictions': bool(np.isfinite(values).all()),
                'test_has_no_targets': 'outcome' not in test.columns,
                'source_unchanged': all((work / key).read_bytes() == value for key, value in release.items())}
            if metric == 'roc_auc':
                checks['probabilities_in_unit_interval'] = bool(((values >= 0) & (values <= 1)).all())
            attempt = {'case': name, 'task_type': 'classification' if metric == 'roc_auc' else 'regression',
                'synthetic_only': True, 'budget_overrides': {'seconds': 45, 'max_trials': 3,
                    'trial_seconds': 8, 'threads': 1, 'llm': False, 'refit': True},
                'wall_seconds': executed['elapsed_seconds'], 'returncode': executed['returncode'],
                'train_rows': len(train), 'submission_rows': len(submission),
                'trials_attempted': report.get('trials_attempted'),
                'trials_successful': report.get('trials_successful'),
                'refits_successful': report.get('refits_successful'),
                'checks': checks, 'passed': all(checks.values()),
                'runtime_path': str(work / 'frankenml_runtime.json'),
                'runtime_sha256': sha(work / 'frankenml_runtime.json'),
                'report_sha256': sha(work / 'frankenml_report.json'),
                'submission_path': str(work / 'submission.csv'),
                'submission_sha256': sha(work / 'submission.csv')}
            evidence['attempts'].append(attempt)
            assert attempt['passed'], f'Synthetic entrypoint checks failed: {name}: {checks}'
        assert len(evidence['attempts']) == 2
        evidence['checks']['two_synthetic_entrypoints_real_fit_csv'] = True
        assert sha(ARCHIVE) == EXPECTED
        evidence['passed'] = True
    except BaseException as exc:
        evidence['failure'] = {'type': type(exc).__name__, 'message': str(exc)}
        raise
    finally:
        evidence['elapsed_seconds'] = time.monotonic() - started
        evidence['completed_utc'] = datetime.now(timezone.utc).isoformat()
        with RECEIPT.open('x') as out:
            json.dump(evidence, out, ensure_ascii=False, indent=2, allow_nan=False)
            out.write('\n')
        print(json.dumps({'passed': evidence['passed'], 'archive_sha256': evidence['archive_sha256'],
            'receipt': str(RECEIPT), 'elapsed_seconds': evidence['elapsed_seconds']}), flush=True)


if __name__ == '__main__':
    main()
