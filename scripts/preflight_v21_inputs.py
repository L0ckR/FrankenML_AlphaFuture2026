#!/usr/bin/env python3
"""Verify prepared task inputs against an exact archive, without fits or scores."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import sys
from unittest.mock import patch
import zipfile


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive', type=Path, required=True)
    parser.add_argument('--source-dir', type=Path, required=True)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--seeds', nargs='+', type=int, default=[20261028, 20261029])
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError('Preflight exists; do not overwrite')
    os.environ.clear()
    os.environ.update({'OMP_NUM_THREADS': '1', 'OPENBLAS_NUM_THREADS': '1', 'MKL_NUM_THREADS': '1', 'FRANKEN_LLM': '0'})
    source = args.source_dir.resolve()
    with zipfile.ZipFile(args.archive) as archive:
        expected = {name: hashlib.sha256(archive.read(name)).hexdigest()
                    for name in archive.namelist() if not name.endswith('/')}
    if any(sha(source / name) != digest for name, digest in expected.items()):
        raise ValueError('Extracted source differs from archive')
    sys.path.insert(0, str(source))
    import numpy as np
    import pandas as pd
    from frankenml_data import load_task, make_split
    manifest = json.loads(args.manifest.read_text())
    rows = []
    with patch.object(np, 'load', side_effect=AssertionError('No evaluator/array loading in preflight')):
        for record in manifest['cases']:
            m = record['metadata']
            directory = Path(record['case_directory'])
            hashes = {'task.md': m['task_sha256'], **m['case_sha256']}
            if not all(sha(directory / name) == digest for name, digest in hashes.items()):
                raise ValueError('Prepared input fingerprint mismatch')
            task = load_task(directory / 'task.md')
            for seed in args.seeds:
                train, valid, details = make_split(task, seed=seed)
                feature_hashes = pd.util.hash_pandas_object(task.X, index=False).to_numpy()
                overlap = int(len(np.intersect1d(task.groups[train], task.groups[valid])))
                outer_groups_overlap = int(len(np.intersect1d(task.groups, task.test_groups)))
                excluded = m.get('excluded_source_outcome_columns', [])
                checks = {
                    'task_type_metric_target': (task.task_type, task.metric, task.target) == (m['task_type'], m['metric'], m['target']),
                    'feature_count': len(task.X.columns) == m['n_features'],
                    'group_and_ids_not_predictors': not any(c in task.X for c in [m['group_column'], *m['id_columns']]),
                    'sibling_outcomes_absent': not any(c in task.train or c in task.test or c in task.X for c in excluded),
                    'test_target_absent': m['target'] not in task.test,
                    'original_class_vocabulary': list(map(str, task.classes)) == (m['class_labels'] or []),
                    'output_semantics': task.output_kind == ('labels' if m['task_type'] == 'classification' else 'regression'),
                    'inner_groups_disjoint': overlap == 0,
                    'outer_groups_disjoint': outer_groups_overlap == 0,
                    'inner_exact_features_disjoint': not len(np.intersect1d(feature_hashes[train], feature_hashes[valid])),
                    'inputs_unchanged': all(sha(directory / name) == digest for name, digest in hashes.items()),
                }
                rows.append({'case': m['name'], 'seed': seed, 'passed': all(checks.values()), 'checks': checks,
                    'task_type': task.task_type, 'metric': task.metric, 'target': task.target,
                    'output_kind': task.output_kind, 'n_features': len(task.X.columns),
                    'classes': list(map(str, task.classes)), 'text_columns': task.task_metadata.get('text_columns', []),
                    'training_rows_before_confirmation': len(train), 'validation_rows_before_confirmation': len(valid),
                    'inner_kind': details['kind'], 'inner_group_overlap': overlap, 'outer_group_overlap': outer_groups_overlap,
                    'train_indices_sha256': hashlib.sha256(np.asarray(train, dtype='<i8').tobytes()).hexdigest(),
                    'valid_indices_sha256': hashlib.sha256(np.asarray(valid, dtype='<i8').tobytes()).hexdigest()})
    modules = {name: Path(module.__file__).resolve() for name, module in sys.modules.items()
               if name.startswith('frankenml_') and getattr(module, '__file__', None)}
    if any(path.parent != source or expected.get(path.name) != sha(path) for path in modules.values()):
        raise ValueError('Imported module not from exact archive')
    result = {'schema_version': 1, 'created_utc': datetime.now(timezone.utc).isoformat(),
        'scope': 'Exact-archive loader and initial split only; independent confirmation is covered in engine_preflight.json',
        'archive_sha256': sha(args.archive), 'archive_path': str(args.archive.resolve()),
        'source_directory': str(source), 'source_module_sha256': {name: sha(path) for name, path in modules.items()},
        'manifest_sha256': sha(args.manifest), 'script_sha256': sha(__file__), 'cases': rows,
        'technical_passed': len(rows) == len(manifest['cases']) * len(args.seeds) and all(row['passed'] for row in rows),
        'model_fits': 0, 'api_calls': 0, 'evaluator_arrays_read': False, 'scores_computed': False,
        'heldout_label_summary_computed': False}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x', encoding='utf-8') as stream:
        json.dump(result, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write('\n')
    print(json.dumps({'output': str(args.output), 'technical_passed': result['technical_passed'], 'checks': len(rows)}))
    return 0 if result['technical_passed'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
