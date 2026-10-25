#!/usr/bin/env python3
"""Seal ten prepared cases and exact archive-derived train-side comparison inputs.

This script never loads evaluator arrays, trains a model, calls a provider or
evaluates predictions. Engine construction is used only to obtain its actual
prospective primary/confirmation assignment and canonical loader matrices.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import pickle
import shutil
import subprocess
import sys
import time
import zipfile


ROOT = Path(__file__).resolve().parents[1]
ORIGINAL = Path('/home/lockr/projects/FrankenML_AlphaFuture2026')
FILES = ('metadata.json', 'task.md', 'data/train.csv', 'data/test.csv',
         'data/data_dictionary.csv', 'data/sample_submission.csv')
CASE_IDS = ('original_regression', 'original_classification_shift', 'glass', 'vehicle',
            'auto_mpg', 'servo', 'banknote_authentication', 'waveform_v1',
            'grid_stability', 'naval_compressor')
MANIFESTS = ('experiments/v16_original/data_manifest.json',
             'experiments/v21_holdout/data_manifest.json',
             'experiments/v21_confirmation_holdout/data_manifest.json')
HISTORICAL = {
    'v7': ('frankenml_solution_v7_flat.zip', 'fcd4f214025559640117dbdf200c1ee5fd11aca23e7ab1358e810931d2193a35'),
    'v15': ('frankenml_solution_v15_flat.zip', '39b2ffd1a711968a5c07838dbb872991c94933055ee11e3b09c337e46851f700'),
    'v19_rev1': ('frankenml_solution_v19_rev1_flat.zip', '6cd14f55c8beaaadb21b7d63b8657c09152f953aa6e9c2d8e4fb03cee45385a4'),
}


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024**2), b''):
            digest.update(block)
    return digest.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def write_new(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x', encoding='utf-8') as stream:
        json.dump(value, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write('\n')


def _native(value):
    if hasattr(value, 'item'):
        value = value.item()
    if value is None or isinstance(value, (str, bool, int, float)):
        return value
    if hasattr(value, 'isoformat'):
        return {'type': type(value).__name__, 'isoformat': value.isoformat()}
    raise TypeError('Unsupported scalar in canonical loader contract: ' + type(value).__name__)


def frame_signature(frame):
    import pandas as pd
    columns = []
    for column in frame:
        series = frame[column]
        entry = {'name': str(column), 'dtype': str(series.dtype)}
        if isinstance(series.dtype, pd.CategoricalDtype):
            entry['categories'] = [_native(x) for x in series.cat.categories]
            entry['ordered'] = bool(series.cat.ordered)
        columns.append(entry)
    values = pd.util.hash_pandas_object(frame, index=True, categorize=False).to_numpy(dtype='<u8')
    return {'rows': len(frame), 'columns': columns, 'attrs': dict(frame.attrs),
            'row_value_hash_sha256': hashlib.sha256(values.tobytes()).hexdigest()}


def bundle_signature(bundle):
    import numpy as np
    import pandas as pd
    y = np.asarray(bundle['y'])
    return {'X': frame_signature(bundle['X']), 'X_test': frame_signature(bundle['X_test']),
            'train_ids': frame_signature(bundle['train_ids']),
            'test_ids': frame_signature(bundle['test_ids']), 'sample': frame_signature(bundle['sample']),
            'split_validation_frame': frame_signature(bundle['split_validation_frame']),
            'classes': [_native(x) for x in bundle['classes']] if bundle['classes'] else None,
            'y': {'rows': len(y), 'dtype': str(y.dtype), 'sha256': hashlib.sha256(y.tobytes()).hexdigest()},
            'groups': frame_signature(pd.DataFrame({'group': bundle['groups']})) if bundle['groups'] is not None else None,
            'test_groups': frame_signature(pd.DataFrame({'group': bundle['test_groups']})) if bundle['test_groups'] is not None else None,
            'task_metadata': bundle['task_metadata'], 'text_columns': bundle['text_columns']}


def extract_archive(path, expected_sha, destination):
    path, destination = Path(path), Path(destination)
    if sha(path) != expected_sha:
        raise ValueError('Current archive SHA differs from explicit preparation request')
    destination.mkdir(parents=True, exist_ok=False)
    with zipfile.ZipFile(path) as archive:
        if archive.testzip() is not None:
            raise ValueError('Archive CRC mismatch')
        names = archive.namelist()
        if len(names) != len(set(names)):
            raise ValueError('Duplicate archive members')
        for name in names:
            item = archive.getinfo(name)
            if (Path(name).name != name or name in {'.', '..'} or item.is_dir()
                    or not (name.endswith('.py') or name == 'requirements.txt')):
                raise ValueError('Only flat Python/requirements archives are accepted')
            (destination/name).write_bytes(archive.read(name))
    if not (destination/'frankenml_engine.py').is_file():
        raise ValueError('Archive has no Engine source')
    return {p.name: sha(p) for p in sorted(destination.iterdir())}


def _no_network(event, args):
    if event in {'socket.connect', 'socket.connect_ex', 'socket.getaddrinfo', 'urllib.Request'}:
        raise PermissionError('Input preparation forbids network and model-provider requests')


def prepare_one(request_path):
    """Fresh-process constructor only; no inherited source-module imports."""
    request = read_json(request_path)
    import numpy as np
    import pandas as pd
    source = Path(request['extracted_source'])
    for name, digest in request['source_files'].items():
        if sha(source/name) != digest:
            raise ValueError('Extracted source changed before initialization')
    sys.addaudithook(_no_network)
    sys.path.insert(0, str(source))
    from frankenml_engine import Engine
    # run_trial is not involved in construction. Refuse any accidental later
    # invocation instead of allowing this utility to become a model executor.
    def forbidden_fit(*args, **kwargs):
        raise RuntimeError('Model execution is forbidden during input preparation')
    Engine.run_trial = forbidden_fit
    case, probe = Path(request['case_directory']), Path(request['probe_directory'])
    shutil.copytree(case, probe)
    start = time.monotonic()
    engine = Engine(probe/'task.md', start, run_id='input_preparation')
    task = engine.task
    if task.task_type not in {'classification', 'regression'} or task.metric not in {'macro_f1', 'rmse'}:
        raise ValueError('Unsupported task/metric for this comparison')
    if len(task.id_columns) != 1 or task.sample.columns.tolist() != [task.id_columns[0], task.target]:
        raise ValueError('Expected one ID and one target output')
    if not task.sample[task.id_columns].equals(task.test[task.id_columns].reset_index(drop=True)):
        raise ValueError('Template order differs from test; explicit adapter required')
    positions = {'train_indices': engine.train_idx, 'valid_indices': engine.valid_idx,
                 'confirmation_indices': engine.confirmation_idx}
    occupied = np.concatenate([np.asarray(v, dtype=np.int64) for v in positions.values()])
    if len(np.unique(occupied)) != len(occupied):
        raise ValueError('Engine produced overlapping split positions')
    positions['excluded_indices'] = np.setdiff1d(np.arange(len(task.X), dtype=np.int64), occupied)
    split = {'schema_version': 1, **{k: np.asarray(v, dtype=np.int64).tolist() for k,v in positions.items()},
             'source_train_sha256': sha(case/'data/train.csv'), 'seed': request['seed'],
             'description': 'Exact current archive Engine constructor, including prospective confirmation; no model fits or split retries'}
    destination = Path(request['artifacts_directory'])
    destination.mkdir(parents=True, exist_ok=False)
    split_path = destination/'common_split.json'
    write_new(split_path, split)
    time_column = engine.split_info.get('details', {}).get('column') if str(engine.split_info.get('kind', '')).startswith('temporal') else None
    group_column = task.task_metadata.get('group_column')
    metadata = {'name': request['case_id'], 'task_type': task.task_type, 'metric': task.metric,
        'target': task.target, 'id_columns': task.id_columns, 'output_column': task.target,
        'output_columns': list(task.sample.columns), 'output_kind': task.output_kind,
        'class_labels': list(task.classes) if task.classes else None, 'group_column': group_column,
        'time_column': time_column, 'text_columns': task.task_metadata.get('text_columns', []),
        'train_rows': len(task.X), 'test_rows': len(task.X_test), 'n_features': len(task.X.columns), 'data_dir': 'data'}
    split_frame = pd.DataFrame(index=range(len(task.X)))
    if group_column:
        split_frame[group_column] = task.groups
    if time_column:
        split_frame[time_column] = task.X[time_column]
    bundle = {'X': task.X, 'y': task.y, 'X_test': task.X_test, 'metadata': metadata,
        'classes': list(task.classes) if task.classes else None, 'sample': task.sample,
        'text_columns': task.task_metadata.get('text_columns', []), 'task_metadata': task.task_metadata,
        'groups': task.groups, 'test_groups': task.test_groups,
        'train_ids': task.train[task.id_columns], 'test_ids': task.test[task.id_columns],
        'split_validation_frame': split_frame}
    bundle_path = destination/'loader_matrices.pkl'
    with bundle_path.open('xb') as stream:
        pickle.dump(bundle, stream, protocol=5)
    # A serialization check, not another loader/preprocessing or model run.
    with bundle_path.open('rb') as stream:
        restored = pickle.load(stream)
    if bundle_signature(restored) != bundle_signature(bundle):
        raise ValueError('Canonical matrix serialization did not preserve exact signatures')
    contract = {'schema_version': 1, 'case_id': request['case_id'],
        'source_archive': request['archive'], 'source_archive_sha256': request['archive_sha256'],
        'source_file_sha256': request['source_files'], 'preparer_sha256': sha(__file__),
        'source_input_sha256': {name: sha(case/name) for name in FILES},
        'split_sha256': sha(split_path), 'engine_split_hash': engine.split_hash,
        'matrix_bundle': {'path': str(bundle_path), 'sha256': sha(bundle_path),
                          'format': 'trusted_local_pandas_numpy_pickle_protocol5'},
        'matrix_signature': bundle_signature(bundle), 'canonical_metadata': metadata,
        'outer_labels_read': False, 'models_fitted': 0, 'provider_calls': 0,
        'train_label_scope': 'supplied_training_file_only; confirmation labels excluded from search by fixed indices',
        'backend_feature_transforms': 'Backend-specific transforms may differ; this artifact fixes their common raw matrix'}
    contract_path = destination/'input_contract.json'
    write_new(contract_path, contract)
    report = {'case_id': request['case_id'], 'seed': request['seed'],
        'common_split': {'path': str(split_path), 'sha256': sha(split_path),
            'engine_split_hash': engine.split_hash, 'source_archive_sha256': request['archive_sha256'],
            'source_train_sha256': split['source_train_sha256']},
        'input_contract': {'path': str(contract_path), 'sha256': sha(contract_path)},
        'split_counts': {k: len(v) for k,v in positions.items()}, 'split_info': engine.split_info,
        'canonical_metadata': metadata, 'effective_llm_disabled_reason': getattr(engine, 'effective_llm_disabled_reason', None),
        'models_fitted': 0, 'provider_calls': 0, 'outer_labels_read': False,
        'constructor_writes': 'Exact Engine also writes training-only fallback/diagnostic artifacts in isolated probe directory; no predictions evaluated',
        'constructor_directory': str(engine.directory), 'elapsed_seconds': time.monotonic()-start}
    write_new(destination/'preparation_report.json', report)
    return report


def prepare(archive, archive_sha256, output_root, manifest_path, *, seed=20261028):
    output_root, manifest_path, archive = Path(output_root).resolve(), Path(manifest_path).resolve(), Path(archive).resolve()
    if manifest_path.exists():
        raise FileExistsError('Output manifest already exists; never overwrite a preparation')
    output_root.mkdir(parents=True, exist_ok=False)
    write_new(output_root/'preparation_started.json', {'archive': str(archive), 'archive_sha256': archive_sha256,
        'seed': seed, 'script_sha256': sha(__file__), 'models_permitted': False, 'outer_reads_permitted': False})
    extracted = output_root/'source'
    source_files = extract_archive(archive, archive_sha256, extracted)
    originals, manifest_seals = {}, []
    for relative in MANIFESTS:
        path = ROOT/relative
        data = read_json(path)
        manifest_seals.append({'path': str(path), 'sha256': sha(path)})
        for item in data['cases']:
            key = item['metadata']['name']
            if key in originals:
                raise ValueError('Repeated case ID across prepared manifests')
            originals[key] = item
    if set(originals) != set(CASE_IDS):
        raise ValueError('Prepared manifests do not contain exactly the ten preselected cases')
    historical = {}
    for name, (filename, digest) in HISTORICAL.items():
        path = ROOT/'submissions'/filename
        if sha(path) != digest:
            raise ValueError('Historical archive differs from recorded release: ' + name)
        historical[name] = {'path': str(path), 'sha256': digest,
                            'comparison_scope': 'historical_version_diagnostic_own_loader_and_split'}
    env = {k:v for k,v in os.environ.items() if k in {'PATH','HOME','LANG','LC_ALL','LD_LIBRARY_PATH','TMPDIR'}}
    env.update(FRANKEN_LLM='0', FRANKEN_LLM_FEATURES='0', FRANKEN_POLICY='optuna',
               FRANKEN_SECONDS='10620', FRANKEN_MAX_TRIALS='200', FRANKEN_THREADS='1',
               FRANKEN_MEMORY_MB='32768', FRANKEN_SEED=str(seed),
               OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1', NUMEXPR_NUM_THREADS='1',
               PYTHONHASHSEED=str(seed), PYTHONNOUSERSITE='1')
    cases = {}
    for case_id in CASE_IDS:
        item = originals[case_id]
        metadata, source_case = item['metadata'], Path(item['case_directory'])
        case = output_root/'cases'/case_id
        case.mkdir(parents=True)
        seals = {'task.md': metadata['task_sha256'], **metadata['case_sha256']}
        for name, digest in seals.items():
            if name not in FILES or name == 'metadata.json':
                raise ValueError('Unexpected source case file')
            if sha(source_case/name) != digest:
                raise ValueError('Prepared input changed: ' + case_id + '/' + name)
            (case/name).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source_case/name, case/name)
        # This small metadata is for the benchmark harness only; no evaluator
        # paths or source-row labels are copied into case directories.
        public = {k:metadata.get(k) for k in ('name','task_type','metric','target','id_columns','class_labels',
            'group_column','time_column','text_columns','train_rows','test_rows','n_features','output_column','output_columns','output_kind')}
        public['data_dir'] = 'data'
        write_new(case/'metadata.json', public)
        request = {'case_id': case_id, 'case_directory': str(case), 'seed': seed,
            'archive': str(archive), 'archive_sha256': archive_sha256, 'extracted_source': str(extracted),
            'source_files': source_files, 'probe_directory': str(output_root/'engine_probes'/case_id),
            'artifacts_directory': str(output_root/'contracts'/case_id)}
        request_path = output_root/'requests'/f'{case_id}.json'
        write_new(request_path, request)
        log = output_root/'requests'/f'{case_id}.log'
        with log.open('x') as stream:
            completed = subprocess.run([sys.executable, str(Path(__file__).resolve()), '_worker',
                                        '--request', str(request_path)], env=env, cwd=output_root,
                                        stdout=stream, stderr=subprocess.STDOUT, timeout=180)
        if completed.returncode:
            raise RuntimeError('Constructor preparation failed; retained log: ' + str(log))
        report_path = Path(request['artifacts_directory'])/'preparation_report.json'
        report = read_json(report_path)
        diagnostic = case_id.startswith('original_')
        case_metadata = dict(metadata)
        case_metadata.update(report['canonical_metadata'])
        case_metadata.update(diagnostic=diagnostic, fresh_holdout=not diagnostic,
            independent_holdout=not diagnostic, audit_labels_previously_revealed=diagnostic,
            evaluation_scope='previously_exposed_original_task_development_diagnostic' if diagnostic else 'preselected_locally_unused_fixed_holdout',
            evaluator_arrays_reopened=False, models_run_during_preparation=False)
        cases[case_id] = {'case_directory': str(case), 'metadata': case_metadata,
            'task_sha256': sha(case/'task.md'), 'case_sha256': {name:sha(case/name) for name in FILES if name.startswith('data/')},
            'input_sha256': {name:sha(case/name) for name in FILES},
            'evaluator_path': metadata['evaluator_path'], 'evaluator_sha256': metadata['evaluator_sha256'],
            'common_split': report['common_split'], 'input_contract': report['input_contract'],
            'preparation_report': {'path':str(report_path),'sha256':sha(report_path)},
            'confirmation_available': bool(report['split_counts']['confirmation_indices']),
            'source_case_directory': str(source_case), 'source_input_seals': seals}
    manifest = {'schema_version':1, 'version':'v21_full_comparison_fixed_inputs_v1',
        'seed':seed, 'cases':cases, 'source_manifests':manifest_seals,
        'current_archive':{'path':str(archive),'sha256':archive_sha256,'extracted_source_sha256':source_files},
        'historical_archives':historical, 'preparation_script_sha256':sha(__file__),
        'input_root':str(output_root), 'outer_labels_read':False, 'models_fitted':0, 'provider_calls':0,
        'new_cases':list(CASE_IDS[2:]), 'exposed_diagnostic_cases':list(CASE_IDS[:2]),
        'execution_plan_frozen':False, 'outer_evaluation_authority':'external coordinator after all predeclared receipts',
        'limits':{'small_confirmation_infeasible_cases_retained':True,
            'historical_versions_not_matched_split_ablations':True,
            'lightautoml_validation_trained_only_no_full_refit':True,
            'public_historical_sources_not_claimed_pretraining_novel':True}}
    write_new(manifest_path, manifest)
    write_new(output_root/'sealed.json', {'manifest':str(manifest_path),'sha256':sha(manifest_path),
        'outer_labels_read':False,'models_fitted':0,'provider_calls':0})
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=['prepare','_worker'])
    parser.add_argument('--archive', type=Path)
    parser.add_argument('--archive-sha256')
    parser.add_argument('--output-root', type=Path, default=ROOT/'.local_setup/v21_full_comparison_inputs')
    parser.add_argument('--manifest', type=Path, default=ROOT/'experiments/v21_full_comparison/data_manifest.json')
    parser.add_argument('--seed', type=int, default=20261028)
    parser.add_argument('--request', type=Path)
    args = parser.parse_args()
    if args.command == '_worker':
        prepare_one(args.request)
    else:
        if not args.archive or not args.archive_sha256:
            parser.error('prepare requires an explicitly finalized archive and its SHA256')
        manifest = prepare(args.archive,args.archive_sha256,args.output_root,args.manifest,seed=args.seed)
        print(json.dumps({'cases':list(manifest['cases']),'manifest':str(args.manifest),
                          'outer_labels_read':False,'models_fitted':0}))


if __name__ == '__main__':
    main()
