#!/usr/bin/env python3
"""Initialize an exact release on copied inputs, without workers, scores or API.

Only task files named in the preparation manifest are copied. Evaluator files
are never opened. The normal constructor may write an emergency prior and
fit its fixed X-only clustering standardizer; neither is a model experiment.
"""
import argparse
from contextlib import ExitStack
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import time
from unittest.mock import patch
import zipfile


def file_sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def json_sha(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
        separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive', type=Path, required=True)
    parser.add_argument('--source-dir', type=Path, required=True)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--copy-root', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--seeds', nargs='+', type=int, default=[20261026, 20261027])
    args = parser.parse_args()
    # Do not read or log any inherited provider credentials/configuration.
    os.environ.clear()
    os.environ.update({'OMP_NUM_THREADS': '1', 'OPENBLAS_NUM_THREADS': '1', 'MKL_NUM_THREADS': '1',
        'FRANKEN_SECONDS': '10620', 'FRANKEN_THREADS': '8', 'FRANKEN_MEMORY_MB': '26000',
        'FRANKEN_MAX_TRIALS': '72', 'FRANKEN_MAX_SECONDARY_FITS': '8',
        'FRANKEN_LLM_MAX_CALLS': '12', 'FRANKEN_LLM_MAX_TOKENS': '64000',
        'FRANKEN_LLM_CONTEXT_CHARS': '18000', 'FRANKEN_LLM_LOOP': 'adaptive',
        'FRANKEN_LLM_FEATURES': '1', 'FRANKEN_LLM_TOOLKIT': '1'})
    source = args.source_dir.resolve()
    archive_sha = file_sha(args.archive)
    with zipfile.ZipFile(args.archive) as archive:
        expected = {name: hashlib.sha256(archive.read(name)).hexdigest()
                    for name in archive.namelist() if not name.endswith('/')}
    for name, digest in expected.items():
        if file_sha(source / name) != digest:
            raise RuntimeError('Extracted release differs from archive: ' + name)
    sys.path.insert(0, str(source))
    import numpy as np
    import pandas as pd
    import frankenml_engine as module
    from frankenml_engine import Engine
    from frankenml_llm import Planner
    from frankenml_decisions import build_decision_state
    loaded = {}
    for name, item in list(sys.modules.items()):
        if name.startswith('frankenml_') and getattr(item, '__file__', None):
            path = Path(item.__file__).resolve()
            if path.parent != source or expected.get(path.name) != file_sha(path):
                raise RuntimeError('Unexpected imported source: ' + name)
            loaded[path.name] = expected[path.name]
    manifest = json.loads(args.manifest.read_text())
    args.copy_root.mkdir(parents=True, exist_ok=False)
    outputs = []
    warnings = []
    started = time.monotonic()

    def forbidden(*unused_args, **unused_kwargs):
        raise AssertionError('Preflight attempted a worker, score, API, or array load')

    with ExitStack() as stack:
        stack.enter_context(patch.object(module, 'run_worker', side_effect=forbidden))
        stack.enter_context(patch.object(module, 'score_predictions', side_effect=forbidden))
        stack.enter_context(patch.object(Planner, '_chat', side_effect=forbidden))
        stack.enter_context(patch.object(Planner, '_sdk_chat', side_effect=forbidden))
        stack.enter_context(patch.object(np, 'load', side_effect=forbidden))
        for entry in manifest['cases']:
            metadata = entry['metadata']
            original = Path(entry['case_directory'])
            input_hashes = {'task.md': metadata['task_sha256'], **metadata['case_sha256']}
            for seed in args.seeds:
                row = {'case': metadata['name'], 'seed': seed, 'modes': {}}
                signatures = []
                for mode in ('offline', 'adaptive'):
                    try:
                        destination = args.copy_root / metadata['name'] / str(seed) / mode
                        destination.mkdir(parents=True)
                        for relative, digest in input_hashes.items():
                            source_file = original / relative
                            if file_sha(source_file) != digest:
                                raise RuntimeError('Task input fingerprint mismatch: ' + relative)
                            target = destination / relative
                            target.parent.mkdir(parents=True, exist_ok=True)
                            shutil.copyfile(source_file, target)
                            if file_sha(target) != digest:
                                raise RuntimeError('Copied task fingerprint mismatch: ' + relative)
                        os.environ['FRANKEN_SEED'] = str(seed)
                        os.environ['FRANKEN_LLM'] = '1' if mode == 'adaptive' else '0'
                        engine = Engine(destination / 'task.md', time.monotonic())
                        train, valid, confirmation = engine.train_idx, engine.valid_idx, engine.confirmation_idx
                        partitions = {'train': train, 'validation': valid, 'confirmation': confirmation}
                        index_hashes = {key: hashlib.sha256(np.asarray(value, dtype=np.int64).tobytes()).hexdigest()
                                        for key, value in partitions.items()}
                        pair_overlap = {a + '_' + b: int(len(np.intersect1d(partitions[a], partitions[b])))
                                        for a, b in (('train', 'validation'), ('train', 'confirmation'), ('validation', 'confirmation'))}
                        group_overlap = {}
                        if engine.task.groups is not None:
                            group_overlap = {a + '_' + b: int(len(np.intersect1d(engine.task.groups[partitions[a]],
                                engine.task.groups[partitions[b]]))) for a, b in (('train', 'validation'),
                                    ('train', 'confirmation'), ('validation', 'confirmation'))}
                        hashes = pd.util.hash_pandas_object(engine.task.X, index=False).to_numpy()
                        feature_overlap = {a + '_' + b: int(len(np.intersect1d(hashes[partitions[a]], hashes[partitions[b]])))
                                           for a, b in (('train', 'validation'), ('train', 'confirmation'), ('validation', 'confirmation'))}
                        conf = engine.split_info.get('confirmation') or {}
                        config = engine.config.__dict__.copy()
                        drafts = engine.graph.drafts
                        recipe_fingerprints = [engine.graph.semantic_fingerprint(recipe) for recipe in drafts]
                        state = build_decision_state([], [], task_type=engine.task.task_type,
                            metric=engine.task.metric, task_metadata=engine.task.task_metadata)
                        checks = {
                            'requested_config_mode': engine.config.llm == (mode == 'adaptive'),
                            'planner_mode': engine.planner.enabled == (mode == 'adaptive'),
                            'no_api_configured_or_called': not engine.planner.available and engine.planner.calls == 0,
                            'zero_model_or_secondary_fits': not engine.records and not engine.successes and engine.secondary_fits_attempted == 0,
                            'partition_rows_disjoint': not any(pair_overlap.values()),
                            'declared_groups_disjoint': not any(group_overlap.values()),
                            'task_type_metric': (engine.task.task_type, engine.task.metric) == (metadata['task_type'], metadata['metric']),
                            'no_group_predictor': not metadata.get('group_column') or metadata['group_column'] not in engine.task.X,
                            'target_profile_only_search_training': engine.task.y is None or engine.task.profile['target_summary']['scope'] == 'search_training_only',
                            'unsupervised_labels_absent': engine.task.task_type not in ('clustering', 'anomaly_detection') or engine.task.y is None,
                            'secondary_cap': engine.max_secondary_fits == 8,
                            'decision_state_untrained': not state['trials'] and not state['recipes'],
                            'inputs_unmodified': all(file_sha(original / path) == digest and file_sha(destination / path) == digest
                                                     for path, digest in input_hashes.items()),
                        }
                        for name, item in list(sys.modules.items()):
                            if name.startswith('frankenml_') and getattr(item, '__file__', None):
                                path = Path(item.__file__).resolve()
                                if path.parent != source or expected.get(path.name) != file_sha(path):
                                    raise RuntimeError('Late import differs from exact archive: ' + name)
                                loaded[path.name] = expected[path.name]
                        summary = {'passed': all(checks.values()), 'checks': checks,
                            'task_type': engine.task.task_type, 'metric': engine.task.metric,
                            'train_rows': len(engine.task.X), 'feature_count': len(engine.task.X.columns),
                            'classes': list(map(str, engine.task.classes)), 'text_columns': engine.task.task_metadata.get('text_columns', []),
                            'partition_counts': {key: len(value) for key, value in partitions.items()},
                            'partition_hashes': index_hashes, 'split_hash': engine.split_hash, 'split_kind': engine.split_info['kind'],
                            'row_overlap': pair_overlap, 'group_overlap': group_overlap, 'feature_hash_overlap': feature_overlap,
                            'confirmation': conf, 'guard_enabled': engine._supervised_guard_enabled,
                            'selection_kind': engine.task.profile['selection_kind'],
                            'class_counts_search_training': engine.task.profile.get('target_summary', {}).get('class_counts'),
                            'recipe_count': len(drafts), 'recipe_list_sha256': json_sha(recipe_fingerprints),
                            'initial_recipe_prefix': [{'family': recipe['family'], 'fingerprint': digest}
                                for recipe, digest in list(zip(drafts, recipe_fingerprints))[:8]],
                            'hypothesis_sha256': json_sha(engine.task.profile['temporal_history_hypothesis']),
                            'configuration': {key: config[key] for key in ('seconds', 'threads', 'memory_mb', 'max_trials',
                                'max_secondary_fits', 'seed', 'llm', 'llm_features', 'llm_loop')},
                            'fixed_clustering_geometry_constructed': engine.task.task_type == 'clustering',
                            'emergency_prior_only': engine.submission_state is not None and not engine.submission_state['trained_prediction']}
                        row['modes'][mode] = summary
                        signatures.append({key: summary[key] for key in ('partition_counts', 'partition_hashes',
                            'split_hash', 'split_kind', 'confirmation', 'recipe_list_sha256', 'hypothesis_sha256',
                            'class_counts_search_training', 'selection_kind')})
                        if mode == 'adaptive' and engine._supervised_guard_enabled and not conf.get('enabled'):
                            warnings.append({'case': metadata['name'], 'seed': seed,
                                'kind': 'supervised_confirmation_unavailable', 'reason': conf.get('reason'),
                                'implication': 'No independent final comparison is possible; final policy must retain clean automatic anchor.'})
                        if mode == 'adaptive' and engine.task.task_type == 'ranking' and any(feature_overlap.values()):
                            warnings.append({'case': metadata['name'], 'seed': seed,
                                'kind': 'duplicate_features_across_disjoint_queries', 'overlap': feature_overlap,
                                'implication': 'Query-disjoint does not establish independent demographic-profile components.'})
                        del engine
                    except Exception as exc:
                        row['modes'][mode] = {'passed': False, 'error_type': type(exc).__name__, 'error': str(exc)[:1600]}
                row['same_initialization_across_modes'] = len(signatures) == 2 and signatures[0] == signatures[1]
                row['passed'] = row['same_initialization_across_modes'] and all(value['passed'] for value in row['modes'].values())
                outputs.append(row)
                print(json.dumps({'case': row['case'], 'seed': seed, 'passed': row['passed'],
                                  'rows': row['modes'].get('adaptive', {}).get('partition_counts'),
                                  'confirmation_enabled': row['modes'].get('adaptive', {}).get('confirmation', {}).get('enabled')}), flush=True)
    result = {'schema_version': 1, 'created_utc': datetime.now(timezone.utc).isoformat(),
        'archive_path': str(args.archive.resolve()), 'archive_sha256': archive_sha,
        'manifest_sha256': file_sha(args.manifest), 'script_sha256': file_sha(__file__),
        'source_directory': str(source), 'imported_source_sha256': loaded, 'cases': outputs,
        'case_seed_pairs': len(outputs), 'engine_constructors': 2 * len(outputs),
        'expected_case_seed_pairs': len(manifest['cases']) * len(args.seeds),
        'technical_passed': bool(outputs) and len(outputs) == len(manifest['cases']) * len(args.seeds)
            and all(row['passed'] for row in outputs),
        'all_supervised_confirmation_reserves_available': not any(w['kind'] == 'supervised_confirmation_unavailable' for w in warnings),
        'warnings': warnings, 'wall_seconds': round(time.monotonic() - started, 3),
        'worker_or_model_fits': 0, 'api_calls': 0, 'evaluator_arrays_read': False, 'scores_computed': False,
        'limitations': ['Constructor/initial split and recipe parity only; no trained performance or successful final selection is established.',
            'Clustering constructs its fixed X-only evaluation standardizer; supervised cases write only their untrained emergency prior on copies.',
            'Confirmation labels were not queried by the preflight; only constructor-published search-training class support is reported.']}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x') as stream:
        json.dump(result, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write('\n')
    print(json.dumps({'output': str(args.output), 'technical_passed': result['technical_passed'],
                      'all_supervised_confirmation_reserves_available': result['all_supervised_confirmation_reserves_available'],
                      'warnings': warnings}), flush=True)
    return 0 if result['technical_passed'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
