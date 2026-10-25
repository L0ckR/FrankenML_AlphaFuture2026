#!/usr/bin/env python3
"""V25 constructor-only worker: V21 contracts with a valid Engine-generated run ID.

No agent source is patched. The retained v21 helper supplies serialization and
signatures; this worker permits no model execution, network or evaluator reads.
"""
import argparse
from pathlib import Path
import pickle
import shutil
import sys
import time
from prepare_v21_comparison_inputs import (FILES, sha, read_json, write_new,
    bundle_signature, _no_network)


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
    engine = Engine(probe/'task.md', start)
    task = engine.task
    if task.task_type not in {'classification', 'regression'} or task.metric not in {'macro_f1', 'rmse'}:
        raise ValueError('Unsupported task/metric for this comparison')
    if len(task.id_columns) != 1 or task.sample_submission.columns.tolist() != [task.id_columns[0], task.target]:
        raise ValueError('Expected one ID and one target output')
    if not task.sample_submission[task.id_columns].equals(task.test[task.id_columns].reset_index(drop=True)):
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
        'output_columns': list(task.sample_submission.columns), 'output_kind': task.output_kind,
        'class_labels': list(task.classes) if task.classes else None, 'group_column': group_column,
        'time_column': time_column, 'text_columns': task.task_metadata.get('text_columns', []),
        'train_rows': len(task.X), 'test_rows': len(task.X_test), 'n_features': len(task.X.columns), 'data_dir': 'data'}
    split_frame = pd.DataFrame(index=range(len(task.X)))
    if group_column:
        split_frame[group_column] = task.groups
    if time_column:
        split_frame[time_column] = task.X[time_column]
    bundle = {'X': task.X, 'y': task.y, 'X_test': task.X_test, 'metadata': metadata,
        'classes': list(task.classes) if task.classes else None, 'sample': task.sample_submission,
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

if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--request",type=Path,required=True)
    prepare_one(parser.parse_args().request)
