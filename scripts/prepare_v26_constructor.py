#!/usr/bin/env python3
"""Exact-archive constructor audit; no fits, credentials, network or outer labels."""
import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import shutil
import sys
import time


def read(path): return json.loads(Path(path).read_text())
def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def write(path, value):
    with Path(path).open('x') as stream:
        json.dump(value, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write('\n')


def prepare(request):
    import numpy as np
    source = Path(request['source'])
    assert all(sha(source/name) == digest for name, digest in request['source_files'].items())
    def no_network(event, args):
        if event in {'socket.connect', 'socket.connect_ex', 'socket.getaddrinfo'}:
            raise RuntimeError('Network forbidden in constructor preflight')
    sys.addaudithook(no_network)
    sys.path.insert(0, str(source))
    from frankenml_engine import Engine
    def no_fit(*args, **kwargs): raise RuntimeError('Fitting forbidden in constructor preflight')
    Engine.run_trial = no_fit
    target = Path(request['probe'])
    shutil.copytree(request['case_directory'], target)
    engine = Engine(target/'task.md', time.monotonic())
    task = engine.task
    positions = {'train_indices': np.asarray(engine.train_idx, dtype='<i8'),
                 'valid_indices': np.asarray(engine.valid_idx, dtype='<i8'),
                 'confirmation_indices': np.asarray(getattr(engine, 'confirmation_idx', []), dtype='<i8')}
    occupied = np.concatenate(list(positions.values()))
    assert len(np.unique(occupied)) == len(occupied)
    positions['excluded_indices'] = np.setdiff1d(np.arange(len(task.X), dtype='<i8'), occupied)
    split = {key: value.tolist() for key, value in positions.items()}
    split.update(seed=request['seed'], source_train_sha256=sha(target/'data/train.csv'))
    out = Path(request['output']); out.mkdir(parents=True, exist_ok=False)
    write(out/'split.json', split)
    actual_hash = hashlib.sha256(b''.join(positions[k].tobytes() for k in
        ('train_indices', 'valid_indices', 'confirmation_indices'))).hexdigest()
    assert actual_hash == engine.split_hash, 'Reported split hash differs from exact index arrays'
    usage = engine.planner.summary()
    initial_count = len(getattr(engine, 'initial_recipe_keys', []))
    meta = {'task_type': task.task_type, 'metric': task.metric, 'target': task.target,
            'id_columns': task.id_columns, 'output_column': task.target,
            'output_columns': list(task.sample_submission.columns), 'output_kind': task.output_kind,
            'class_labels': list(task.classes) if task.classes else None,
            'train_rows': len(task.X), 'test_rows': len(task.X_test), 'n_features': len(task.X.columns)}
    report = {'schema_version': 1, 'case': request['case'], 'arm': request['arm'],
        'archive_sha256': request['archive_sha256'], 'source_files': request['source_files'],
        'input_sha256': request['input_sha256'], 'worker_sha256': sha(__file__),
        'common_split': {'path': str((out/'split.json').resolve()), 'sha256': sha(out/'split.json'),
                         'engine_split_hash': actual_hash},
        'canonical_metadata': meta, 'split_info': engine.split_info,
        'effective_config': asdict(engine.config), 'planner_limits': {key: usage.get(key) for key in
            ('max_calls', 'max_output_tokens', 'budget_mode', 'context_budget', 'api_limit_source', 'output_limit_source')},
        'initial_portfolio_size': initial_count,
        'legacy_first_planning_model_count_threshold': min(initial_count, max(3, engine.config.max_trials//3)),
        'models_fitted': 0, 'provider_calls': 0, 'outer_labels_read': False,
        'credential_free': True, 'network_blocked': True,
        'constructor_only_fallback_not_evaluated': True}
    write(out/'constructor.json', report)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--request', type=Path, required=True)
    prepare(read(parser.parse_args().request))
