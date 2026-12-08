"""Freeze the isolated atomic planner response contract; never replace an archive."""
from __future__ import annotations
import ast
import hashlib
import json
from pathlib import Path
import zipfile

ROOT = Path(__file__).resolve().parents[3]
HERE = ROOT / 'versions/v41_rev12_singleton_envelope'
PARENT = ROOT / 'submissions/frankenml_solution_v41_rev11_atomic_planner_candidate_flat.zip'
PARENT_SHA = '622a9baac1a19d7db6f0049390042e4a019948196ad19a42579fa48acbb88cef'
OUT = ROOT / 'submissions/frankenml_solution_v41_rev12_singleton_envelope_candidate_flat.zip'

def sha(value): return hashlib.sha256(value).hexdigest()

def main():
    if sha(PARENT.read_bytes()) != PARENT_SHA:
        raise ValueError('Parent archive differs from the reviewed release')
    if OUT.exists() or (HERE / 'release.json').exists():
        raise FileExistsError('Release exists; do not overwrite')
    files = {p.name: p.read_bytes() for p in (HERE / 'src').glob('*.py')}
    with zipfile.ZipFile(PARENT) as archive:
        if len(files) != 57 or set(files) != set(archive.namelist()):
            raise ValueError('Flat Python inventory changed')
        changed = sorted(n for n, value in files.items() if archive.read(n) != value)
    if changed != ['frankenml_llm.py']:
        raise ValueError('Unexpected changes outside the atomic planner response contract')
    available = {Path(name).stem for name in files}
    for name, value in files.items():
        tree = ast.parse(value, filename=name)
        compile(value, name, 'exec')
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom):
                if node.level: raise ValueError('Relative import in flat archive')
                modules = [node.module or '']
            elif isinstance(node, ast.Import):
                modules = [alias.name for alias in node.names]
            else:
                continue
            if any(m.startswith('frankenml_') and m not in available for m in modules):
                raise ValueError('Missing local module')
    with zipfile.ZipFile(OUT, 'x', compression=zipfile.ZIP_DEFLATED) as archive:
        for name, value in sorted(files.items()):
            info = zipfile.ZipInfo(name, date_time=(2026, 10, 25, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o100644 << 16
            archive.writestr(info, value)
    with zipfile.ZipFile(OUT) as archive:
        if archive.testzip() is not None or len(archive.namelist()) != 57:
            raise ValueError('Invalid archive')
        if any(archive.read(n) != v for n, v in files.items()):
            raise ValueError('Archive differs from source')
    report = {'schema': 'v41_rev12_singleton_envelope_candidate_v1',
        'status': 'candidate_pending_exact_archive_execution_validation',
        'archive': str(OUT), 'archive_sha256': sha(OUT.read_bytes()),
        'parent_archive': str(PARENT), 'parent_sha256': PARENT_SHA,
        'flat_python_files': 57, 'changed_files': changed,
        'files': {n: sha(v) for n, v in sorted(files.items())},
        'model_math_engine_splits_selection_refit_provider_unchanged': True,
        'compile_checks_passed': 57, 'new_ml_fits': 0, 'new_api_calls': 0,
        'outer_data_read': False, 'promoted_submission': False,
        'scope': 'One complete planner decision per request; singleton object containers project losslessly to arrays with raw-envelope provenance; request failures latch all roles without retry. Exact raw provenance, recipe execution and quality guards remain mandatory.',
        'prior_fit_evidence_is_historical': True}
    with (HERE / 'release.json').open('x') as stream:
        json.dump(report, stream, indent=2); stream.write('\n')
    print(json.dumps({k: report[k] for k in ('archive', 'archive_sha256', 'flat_python_files', 'status')}))

if __name__ == '__main__': main()
