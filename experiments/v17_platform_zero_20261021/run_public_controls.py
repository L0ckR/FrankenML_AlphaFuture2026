"""Compare unchanged released archives on complete public inputs, without LLM.

This isolates data/model/output execution from the unknown organizer API run.
It cannot score the official test: its answers are unavailable. Each release
keeps its own shipped defaults (including v7's 36 versus v17's 72 trials).
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import zipfile

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False) + '\n')


def main():
    with (OUT / 'public_controls_started.json').open('x') as handle:
        json.dump({'started_unix': time.time(), 'runner_sha256': sha(__file__),
                   'llm_enabled': False, 'official_test_labels_available': False,
                   'purpose': __doc__, 'python': sys.version}, handle, indent=2)
    outcomes = []
    for case, source in [('regression', 'regression'), ('classification', 'multiclass')]:
        running = []
        for version, cpus in [('v7', '0-7'), ('v17', '8-15')]:
            directory = OUT / 'public_controls' / version / case
            task = directory / 'task'
            task.mkdir(parents=True, exist_ok=False)
            archive = ROOT / 'submissions' / f'frankenml_solution_{version}_flat.zip'
            with zipfile.ZipFile(archive) as packed:
                for name in packed.namelist():
                    assert '/' not in name and '\\' not in name
                    assert name.endswith('.py') or name == 'requirements.txt'
                    (task / name).write_bytes(packed.read(name))
            shutil.copyfile(ROOT / 'official' / f'{case}_task.md', task / 'task.md')
            shutil.copytree(ROOT / 'official' / source, task / source)
            inputs = {'task.md': sha(task / 'task.md')}
            inputs.update({str(p.relative_to(task)): sha(p) for p in (task / source).rglob('*.csv')})
            env = {k: v for k, v in os.environ.items() if not k.startswith(('FRANKEN_', 'OPENAI_', 'ANTHROPIC_'))}
            env['FRANKEN_LLM'] = '0'
            env['PYTHONPATH'] = str(task)
            command = ['taskset', '-c', cpus, sys.executable, 'solution.py', 'task.md']
            write(directory / 'launch.json', {'archive_sha256': sha(archive), 'input_sha256': inputs,
                'cpus': cpus, 'command': command, 'overrides': {'FRANKEN_LLM': '0'},
                'provider_called': False, 'defaults_preserved': True, 'started_unix': time.time()})
            log = (directory / 'process.log').open('x')
            process = subprocess.Popen(command, cwd=task, env=env, stdout=log, stderr=subprocess.STDOUT)
            running.append((version, directory, process, log, time.monotonic(), inputs, archive))
        for version, directory, process, log, started, inputs, archive in running:
            try:
                code = process.wait(timeout=max(1., 10665 - (time.monotonic() - started)))
            except subprocess.TimeoutExpired:
                process.terminate()
                code = process.wait(timeout=10)
            log.close()
            task = directory / 'task'
            runtime_path, report_path = task / 'frankenml_runtime.json', task / 'frankenml_report.json'
            runtime = json.loads(runtime_path.read_text()) if runtime_path.exists() else {}
            report = json.loads(report_path.read_text()) if report_path.exists() else {}
            for name, value in [('runtime.json', runtime), ('report.json', report)]:
                write(directory / name, value)
            with zipfile.ZipFile(archive) as packed:
                source_ok = all((task / name).read_bytes() == packed.read(name) for name in packed.namelist())
            result = {'version': version, 'case': case, 'returncode': code,
                'runtime_wall_seconds': runtime.get('wall_seconds'),
                'source_unchanged': source_ok, 'inputs_unchanged': all(sha(task / p) == v for p, v in inputs.items()),
                'submission_sha256': sha(task / 'submission.csv') if (task / 'submission.csv').exists() else None,
                'runtime_status': runtime.get('status'), 'submission_verified': runtime.get('submission_verified'),
                'trials_attempted': report.get('trials_attempted'), 'trials_successful': report.get('trials_successful'),
                'refits_successful': report.get('refits_successful'), 'platform_score': None,
                'llm_enabled': False, 'official_test_quality_measured': False}
            write(directory / 'result.json', result)
            outcomes.append(result)
            write(OUT / 'public_controls_progress.json', outcomes)
            print(json.dumps(result), flush=True)
    write(OUT / 'public_controls.json', outcomes)


if __name__ == '__main__':
    main()
