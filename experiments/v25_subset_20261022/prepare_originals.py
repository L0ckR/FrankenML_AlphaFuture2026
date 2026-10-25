"""Copy sealed original tasks; construct exact V24 inner splits without fitting."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'scripts'))
import prepare_v21_comparison_inputs as shared
from prepare_v25_contracts import SETTINGS, WORKER, ARCHIVE_SHA

SOURCE = ROOT / 'experiments/v21_rev1_comparison_inputs_r2/data_manifest.json'
SOURCE_SHA = 'e810b8eedefbb68f950abb39ff363fc377665842930fc1d4e8092d2addec8b18'
IDS = ('original_regression', 'original_classification_shift')


def prepare(output):
    if shared.sha(SOURCE) != SOURCE_SHA:
        raise ValueError('Original input manifest changed')
    original = shared.read_json(SOURCE)
    output.mkdir(parents=True, exist_ok=False)
    archive = ROOT / 'experiments/v25_subset_20261022/baseline_v24_flat.zip'
    files = shared.extract_archive(archive, ARCHIVE_SHA, output / 'source')
    env = {k: v for k, v in os.environ.items() if k in {'PATH', 'LANG', 'LC_ALL', 'LD_LIBRARY_PATH', 'TMPDIR'}}
    env.update(SETTINGS)
    shared.write_new(output / 'started.json', {'archive_sha256': ARCHIVE_SHA,
        'source_manifest_sha256': SOURCE_SHA, 'script_sha256': shared.sha(__file__),
        'worker_sha256': shared.sha(WORKER), 'settings': SETTINGS,
        'models_fitted': 0, 'provider_calls': 0, 'outer_arrays_opened': False})
    cases = {}
    for name in IDS:
        entry = original['cases'][name]
        case = output / 'cases' / name
        for relative in shared.FILES:
            source = Path(entry['case_directory']) / relative
            if shared.sha(source) != entry['input_sha256'][relative]:
                raise ValueError('Original task bytes changed: ' + name)
            destination = case / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, destination)
        request = {'case_id': name, 'case_directory': str(case), 'seed': 20261028,
            'archive': str(archive), 'archive_sha256': ARCHIVE_SHA,
            'extracted_source': str(output / 'source'), 'source_files': files,
            'probe_directory': str(output / 'probes' / name),
            'artifacts_directory': str(output / 'contracts' / name)}
        request_path = output / 'requests' / (name + '.json')
        shared.write_new(request_path, request)
        with request_path.with_suffix('.log').open('x') as log:
            result = subprocess.run([sys.executable, str(WORKER), '--request', str(request_path)],
                cwd=output, env=env, stdout=log, stderr=subprocess.STDOUT, timeout=180)
        if result.returncode:
            raise RuntimeError('Constructor-only preparation failed; inspect ' + str(request_path))
        report_path = Path(request['artifacts_directory']) / 'preparation_report.json'
        report = shared.read_json(report_path)
        cases[name] = {**entry, 'case_directory': str(case),
            'metadata': {**entry['metadata'], **report['canonical_metadata']},
            'common_split': report['common_split'], 'input_contract': report['input_contract'],
            'preparation_report': {'path': str(report_path), 'sha256': shared.sha(report_path)},
            'confirmation_available': bool(report['split_counts']['confirmation_indices'])}
    shared.write_new(output / 'data_manifest.json', {'schema_version': 1, 'seed': 20261028,
        'cases': cases, 'source_manifest': {'path': str(SOURCE), 'sha256': SOURCE_SHA},
        'constructor_worker_sha256': shared.sha(WORKER), 'models_fitted': 0,
        'provider_calls': 0, 'outer_arrays_opened': False})


def merge(originals, fresh, output):
    left, right = shared.read_json(originals), shared.read_json(fresh)
    if set(left['cases']) != set(IDS) or set(right['cases']) != {'trec_question_text', 'protein_rmsd'}:
        raise ValueError('Case set differs from preregistration')
    if any(m['seed'] != 20261028 or m['models_fitted'] != 0 or m['provider_calls'] != 0
           or m['outer_arrays_opened'] is not False for m in (left, right)):
        raise ValueError('Input preparation scope differs')
    shared.write_new(output, {'schema_version': 1, 'seed': 20261028,
        'cases': {**left['cases'], **right['cases']},
        'source_manifests': [{'path': str(p), 'sha256': shared.sha(p)} for p in (originals, fresh)],
        'constructor_worker_sha256': shared.sha(WORKER), 'models_fitted': 0,
        'provider_calls': 0, 'outer_arrays_opened': False})
    print(json.dumps({'manifest': str(output), 'sha256': shared.sha(output), 'models_fitted': 0}))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    p = sub.add_parser('prepare'); p.add_argument('--output', type=Path, required=True)
    p = sub.add_parser('merge')
    for key in ('originals', 'fresh', 'output'):
        p.add_argument('--' + key, type=Path, required=True)
    args = parser.parse_args()
    if args.command == 'prepare':
        prepare(args.output.resolve())
    else:
        merge(args.originals.resolve(), args.fresh.resolve(), args.output.resolve())
