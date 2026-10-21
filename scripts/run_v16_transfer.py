#!/usr/bin/env python3
"""Seal, run, then score a three-mode transfer check without external references.

No model or evaluator-label array is opened by freeze. Run never opens labels.
Evaluation requires every sealed case/mode completion and frozen prediction,
then records all scores/failures once. Public original-task research is separate.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import shutil
import signal
import stat
import subprocess
import sys
import threading
import time
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
from run_external_benchmark import digest, read_json, score_values
from run_v15_llm_benchmark import audit_llm, provider_identity, redactor, write_json, jsonl, mode_archive

MODES = ('previous_offline', 'offline', 'adaptive')
INPUTS = ('task.md', 'data/train.csv', 'data/test.csv', 'data/data_dictionary.csv', 'data/sample_submission.csv')
DEPENDENCIES = ('scripts/run_v16_transfer.py', 'scripts/run_v15_llm_benchmark.py', 'scripts/run_external_benchmark.py')
LIMITATIONS = [
    'No independent strong reference is trained by this comparison. Controls are v15 offline and v16 offline; original-task strong-reference research is separate development evidence.',
    'One outer split per case; no statistical significance or causal attribution to individual features or LLM decisions is established.',
    'The LLM provider may be nondeterministic; API timeouts and retries consume the shared wall budget.',
    'Structured citation checks verify observed scalar claims, not free-form reasoning. LLM selection weight is not causal contribution.',
]


def utc():
    return datetime.now(timezone.utc).isoformat()


def comparison_scope(cases):
    """Carry prior exposure and split provenance into every published result."""
    scopes, diagnostic, exposed, synthetic = {}, [], [], []
    for name, case in cases.items():
        meta = case['metadata']
        split = meta.get('split', {})
        revealed = (meta.get('audit_labels_previously_revealed') is True
                    or split.get('audit_labels_previously_revealed') is True)
        is_diagnostic = revealed or meta.get('diagnostic') is True or split.get('diagnostic') is True
        if is_diagnostic:
            diagnostic.append(name)
        if revealed:
            exposed.append(name)
        if meta.get('is_synthetic') is True:
            synthetic.append(name)
        scope = ('previously_exposed_original_task_development_diagnostic' if revealed else
                 'development_diagnostic' if is_diagnostic else 'frozen_transfer_case')
        scopes[name] = {'scope': scope, 'diagnostic': is_diagnostic,
            'audit_labels_previously_revealed': revealed, 'fresh_holdout_claimed': False,
            'independent_holdout_claimed': False,
            'source_split': {k: split[k] for k in ('kind', 'path', 'sha256', 'seed',
                'split_fixed_before_this_preparation', 'no_new_split_or_seed_selection') if k in split},
            'declared_split_fixed_before_agent_run': meta.get('split_fixed_before_agent_run') is True,
            'declared_frozen_before_any_model_run': meta.get('frozen_before_any_model_run') is True}
    scope = ('previously_exposed_original_task_development_diagnostic' if len(exposed) == len(cases) else
             'original_task_development_diagnostic' if len(diagnostic) == len(cases) else
             'mixed_transfer_and_development_diagnostics' if diagnostic else 'frozen_transfer_comparison')
    limitations = [f'{len(cases)} frozen comparison cases; this evaluation does not establish Kaggle Grandmaster capability or SOTA.', *LIMITATIONS]
    if diagnostic:
        limitations.append('Development diagnostic cases: ' + ', '.join(diagnostic) +
            '. Reusing fixed source partitions does not create fresh or independent validation; these metrics are not Boosters scores and cannot establish 30+ points.')
    if exposed:
        limitations.append('Evaluator labels were revealed in earlier development for: ' + ', '.join(exposed) +
            '. The current agent receives no evaluator labels, but this run does not undo that prior exposure.')
    if synthetic:
        limitations.append('Synthetic mechanism cases: ' + ', '.join(synthetic) +
            '. Their designed mechanisms do not demonstrate real-world generalization.')
    selection = ('Source archives, supplied case partitions, mode settings and seeds are fixed before the current comparison runs. '
                 'Source split provenance is recorded per case; no new split is selected by this runner. '
                 'Current comparison scores do not select further release, case, mode, seed, recipe or source changes.')
    if diagnostic:
        selection += (' Earlier development used the diagnostic cases; freezing this replay is not a claim that the source '
                      'was developed without their labels, nor a claim of a newly selected or independent holdout.')
    return {'evaluation_scope': scope, 'case_evaluation_scope': scopes,
            'selection_rule': selection, 'limitations': limitations}


def audit_research(trials, events, results, fits, mode):
    """Independently bind visible tool facts to saved results and worker fits.

    This replays scalar arithmetic and recipe/split provenance, not model
    predictions or free-form reasoning. No evaluator labels are accessed.
    """
    errors, verified, cited, used_fits = [], [], [], set()

    def fail(reason, **details):
        errors.append({'reason': reason, **details})

    def indexed(rows, kind):
        out = {}
        for row in rows:
            key = row.get('trial_id') if isinstance(row, dict) else None
            if not isinstance(key, str) or not key or key in out:
                fail('invalid_or_duplicate_' + kind + '_id', trial_id=key)
            else:
                out[key] = row
        return out

    def same(a, b):
        if isinstance(a, bool) or isinstance(b, bool):
            return type(a) is type(b) and a == b
        if isinstance(a, (int, float)) or isinstance(b, (int, float)):
            return (isinstance(a, (int, float)) and isinstance(b, (int, float))
                    and math.isfinite(a) and math.isfinite(b)
                    and math.isclose(a, b, rel_tol=0., abs_tol=1e-10))
        return type(a) is type(b) and a == b

    trial_map, result_map, fit_map = indexed(trials, 'trial'), indexed(results, 'research'), indexed(fits, 'fit')
    seen = set()
    for result_id, result in result_map.items():
        start_errors = len(errors)
        cached = result.get('cached_from')
        if cached:
            source = result_map.get(cached)
            if not source or cached not in seen or cached not in verified or result.get('new_training_performed') is not False:
                fail('invalid_cached_result_origin', trial_id=result_id)
            elif any(result.get(k) != source.get(k) for k in (
                    'tool', 'action', 'status', 'score', 'utility', 'diagnostics', 'evaluations',
                    'validation_plan', 'experiment', 'parent', 'retrieved_trial_id')):
                fail('cached_result_changed', trial_id=result_id)
            seen.add(result_id)
            if len(errors) == start_errors:
                verified.append(result_id)
            continue
        seen.add(result_id)
        action, tool = result.get('action', {}), result.get('tool')
        if not isinstance(action, dict) or action.get('tool') != tool:
            fail('invalid_research_action_identity', trial_id=result_id)
            continue
        source = trial_map.get(action.get('trial_id'))
        if source is None:
            fail('unknown_recipe_trial', trial_id=result_id)
            continue
        if tool == 'inspect_trial':
            if result.get('status') == 'ok':
                if (result.get('retrieved_trial_id') != source['trial_id']
                        or result.get('new_training_performed') is not False
                        or any(not same(result.get(k), source.get(k)) for k in ('score', 'utility'))):
                    fail('inspection_outcome_mismatch', trial_id=result_id)
                experiment = result.get('experiment', {})
                if any(not same(experiment.get(k), source.get(k)) for k in ('trial_id', 'status', 'score', 'utility')):
                    fail('inspection_recipe_outcome_mismatch', trial_id=result_id)
        elif tool == 'validate_recipe_pair':
            baseline = trial_map.get(action.get('baseline_trial_id'))
            if (baseline is None or baseline is source or source.get('status') != 'ok'
                    or baseline.get('status') != 'ok'):
                fail('invalid_pair_recipe_origin', trial_id=result_id)
                continue
            evaluations = result.get('evaluations')
            if evaluations is None:
                if result.get('status') == 'ok' or result.get('diagnostics', {}).get('validation_audit'):
                    fail('missing_pair_evaluations', trial_id=result_id)
                if len(errors) == start_errors:
                    verified.append(result_id)
                continue
            sides = {}
            for side, recipe in (('candidate', source), ('baseline', baseline)):
                rows = evaluations.get(side, []) if isinstance(evaluations, dict) else []
                sides[side] = {}
                for row in rows:
                    fold = row.get('fold_id')
                    if not isinstance(fold, str) or fold in sides[side]:
                        fail('invalid_or_duplicate_fold', trial_id=result_id, side=side)
                        continue
                    sides[side][fold] = row
                    fit_id = row.get('fit_trial_id')
                    fit = fit_map.get(fit_id)
                    if fit is None:
                        if row.get('status') != 'unavailable' or row.get('score') is not None:
                            fail('missing_secondary_fit', trial_id=result_id, fit_trial_id=fit_id)
                        continue
                    if fit_id in used_fits:
                        fail('secondary_fit_reused', trial_id=result_id, fit_trial_id=fit_id)
                    used_fits.add(fit_id)
                    if (fit.get('purpose') != 'secondary_validation' or not row.get('split_hash')
                            or fit.get('split_hash') != row.get('split_hash')
                            or fit.get('candidate') != recipe.get('candidate')
                            or not recipe.get('semantic_fingerprint')
                            or fit.get('semantic_fingerprint') != recipe.get('semantic_fingerprint')
                            or any(not same(fit.get(k), row.get(k)) for k in ('status', 'score'))):
                        fail('secondary_fit_provenance_mismatch', trial_id=result_id, fit_trial_id=fit_id)
                    if row.get('status') == 'ok' and (fit.get('worker_started') is not True
                            or fit.get('training_completed') is not True):
                        fail('secondary_fit_training_unproven', trial_id=result_id, fit_trial_id=fit_id)
            if sides['candidate'].keys() != sides['baseline'].keys():
                fail('unpaired_fold_ids', trial_id=result_id)
                continue
            gains = []
            for fold, child in sides['candidate'].items():
                parent = sides['baseline'][fold]
                if child.get('split_hash') != parent.get('split_hash'):
                    fail('unpaired_fold_hash', trial_id=result_id, fold_id=fold)
                    continue
                if child.get('status') != 'ok' or parent.get('status') != 'ok':
                    continue
                metric = child.get('metric')
                if metric != parent.get('metric') or metric not in {'rmse', 'macro_f1'}:
                    fail('unsupported_or_unpaired_metric', trial_id=result_id, fold_id=fold)
                    continue
                a, b = child.get('score'), parent.get('score')
                if (not all(isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)
                            for v in (a, b))):
                    fail('invalid_pair_score', trial_id=result_id, fold_id=fold)
                    continue
                gains.append((a - b) * (-1 if metric == 'rmse' else 1))
            summary = result.get('diagnostics', {}).get('validation_audit', {})
            expected = {'paired_folds': len(gains),
                'mean_utility_gain': math.fsum(g / len(gains) for g in gains) if gains else None,
                'min_utility_gain': min(gains) if gains else None}
            if any(not same(summary.get(k), v) for k, v in expected.items()):
                fail('pair_summary_arithmetic_mismatch', trial_id=result_id)
            if (result.get('status') == 'ok') != bool(gains):
                fail('pair_availability_mismatch', trial_id=result_id)
        else:
            fail('unsupported_research_tool', trial_id=result_id)
        if len(errors) == start_errors:
            verified.append(result_id)
    for fit_id in set(fit_map) - used_fits:
        fail('unreferenced_secondary_fit', fit_trial_id=fit_id)

    for event in events:
        if event.get('event') != 'request':
            continue
        summary = event.get('evidence_summary', {})
        visible = indexed(summary.get('research_result_evidence', []), 'visible_research')
        for result_id, evidence in visible.items():
            saved = result_map.get(result_id)
            fields = ('tool', 'action', 'status', 'score', 'utility', 'cached_from', 'retrieved_trial_id')
            if saved is None or any(not same(evidence.get(k), saved.get(k)) for k in fields):
                fail('visible_result_identity_mismatch', call=event.get('call'), trial_id=result_id)
        for fact in summary.get('observed_facts', []):
            fact_id = fact.get('fact_id', '')
            result_id, _, field = fact_id.partition(':')
            if not result_id.startswith('research_'):
                continue
            saved = result_map.get(result_id)
            if result_id not in visible or saved is None:
                fail('research_fact_missing_provenance', call=event.get('call'), fact_id=fact_id)
                continue
            if field in {'status', 'score', 'utility'}:
                expected = saved.get(field)
            elif field in {'validation_audit.mean_utility_gain', 'validation_audit.min_utility_gain', 'validation_audit.paired_folds'}:
                expected = saved.get('diagnostics', {}).get('validation_audit', {}).get(field.split('.')[1])
            else:
                fail('unknown_research_fact', call=event.get('call'), fact_id=fact_id)
                continue
            if not same(fact.get('value'), expected) or result_id not in verified:
                fail('research_fact_source_mismatch', call=event.get('call'), fact_id=fact_id)
            else:
                cited.append({'call': event.get('call'), 'fact_id': fact_id})
    if mode != 'adaptive' and (results or fits):
        fail('offline_research_action')
    return {'passed': not errors, 'errors': errors, 'verified_result_ids': verified,
            'verified_visible_facts': cited, 'secondary_fit_count': len(fit_map),
            'scope': 'Saved tool results, exact recipe and worker split identities, and replayed paired arithmetic; no independent label access or causal reasoning verification.'}


def release_files(path):
    with zipfile.ZipFile(path) as archive:
        names = archive.namelist()
        if len(names) != len(set(names)) or not {'solution.py', 'requirements.txt'} <= set(names):
            raise ValueError('Release requires unique solution.py and requirements.txt')
        for item in archive.infolist():
            name = item.filename
            if (item.is_dir() or Path(name).name != name or '/' in name or '\\' in name
                    or stat.S_ISLNK(item.external_attr >> 16)
                    or not (name.endswith('.py') or name == 'requirements.txt')):
                raise ValueError('Release must contain only flat regular Python files and requirements.txt')
        if sum(item.file_size for item in archive.infolist()) > 100_000_000 or Path(path).stat().st_size > 100_000_000:
            raise ValueError('Release exceeds 100 MB bound')
        files = {name: archive.read(name) for name in names}
    if files['requirements.txt'] != (ROOT / 'official/requirements.txt').read_bytes():
        raise ValueError('Release requirements differ from the supplied original')
    return files


def freeze(args):
    destination = args.output_root.resolve() / 'protocol.json'
    if destination.exists():
        raise FileExistsError('A sealed protocol cannot be replaced')
    if not (10 <= args.seconds <= 10620 and 1 <= args.trials <= 200 and 1 <= args.threads <= 8
            and 512 <= args.memory_mb <= 28000 and 0 <= args.seed <= 2147483647
            and 1 <= args.llm_max_calls <= 1000 and 128 <= args.llm_max_tokens <= 1000000
            and 8000 <= args.llm_context_chars <= 100000):
        raise ValueError('Settings exceed executor limits; silent clamping is forbidden')
    manifest_path = args.manifest.resolve()
    manifest = read_json(manifest_path)
    entries = manifest.get('cases', [])
    if not isinstance(entries, list) or not entries:
        raise ValueError('Manifest has no cases')
    allowed = {str(Path(row['case_directory']).resolve()): row for row in entries}
    selected = [str(p.resolve()) for p in args.case] if args.case else list(allowed)
    if len(set(selected)) != len(selected) or any(p not in allowed for p in selected):
        raise ValueError('Selected cases must be unique entries in the supplied manifest')
    current, previous = args.archive.resolve(), args.previous_archive.resolve()
    release_files(current)
    release_files(previous)
    cases = {}
    for location in selected:
        directory = Path(location)
        metadata = read_json(directory / 'metadata.json')
        if metadata != allowed[location]['metadata']:
            raise ValueError('Case metadata differs from preregistered manifest')
        name = metadata.get('name')
        if name != directory.name or name in cases:
            raise ValueError('Case names must match directories and be unique')
        labels = Path(metadata.get('evaluator_path', directory.parent.parent / 'evaluator' / f'{name}.npz')).resolve()
        if labels.is_relative_to(directory):
            raise ValueError('Evaluator labels must be outside the agent case directory')
        inputs = {p: digest(directory / p) for p in (*INPUTS, 'metadata.json')}
        expected = {'task.md': metadata['task_sha256'], **metadata['case_sha256']}
        if any(inputs.get(p) != value for p, value in expected.items()):
            raise ValueError('Case bytes differ from preparation manifest: ' + name)
        if digest(labels) != metadata['evaluator_sha256']:
            raise ValueError('Evaluator binary differs from preparation manifest: ' + name)
        cases[name] = {'path': location, 'metadata': metadata, 'input_sha256': inputs,
                       'evaluator_path': str(labels), 'evaluator_sha256': digest(labels), 'llm_eligible': True}
    settings = {k: getattr(args, k) for k in ('seconds', 'trials', 'threads', 'memory_mb', 'seed',
                                           'llm_max_calls', 'llm_max_tokens', 'llm_context_chars')}
    settings.update(policy='portfolio', llm_loop='adaptive', llm_features=True)
    versions = {name: importlib.metadata.version(name) for name in
                ('numpy', 'pandas', 'scipy', 'scikit-learn', 'catboost', 'lightgbm', 'xgboost', 'openai')}
    protocol = {'schema_version': 2, 'purpose': 'v16_frozen_three_mode_comparison', 'created_utc': utc(),
                'manifest': str(manifest_path), 'manifest_sha256': digest(manifest_path),
                'archive': str(current), 'archive_sha256': digest(current),
                'previous_archive': str(previous), 'previous_archive_sha256': digest(previous),
                'dependency_sha256': {p: digest(ROOT / p) for p in DEPENDENCIES},
                'python_executable': str(Path(sys.executable).resolve()), 'python_binary_sha256': digest(sys.executable),
                'official_requirements_sha256': digest(ROOT / 'official/requirements.txt'),
                'package_versions': versions, 'settings': settings, 'provider': provider_identity(),
                'cases': cases, 'modes': list(MODES), 'independent_references': False,
                'outer_label_policy': 'Run never opens evaluator labels; evaluate requires every sealed case and all three modes to complete and hash-check first.',
                'llm_audit_policy': 'Reuse the frozen v15 activity/citation audit and separately report v16 research actions. Quality gain and selected LLM weight are not success requirements.',
                'token_policy': 'Observed aggregate output-token budget gates future calls; it does not interrupt a response or account for unknown timeout usage.',
                'test_labels_supplied_to_agent': False, 'credentials_saved': False, **comparison_scope(cases)}
    write_json(destination, protocol)
    print(json.dumps({'protocol': str(destination), 'sha256': digest(destination), 'cases': list(cases)}))
    return 0


def verify_protocol(path):
    path = Path(path)
    protocol = read_json(path)
    if not protocol or protocol.get('purpose') != 'v16_frozen_three_mode_comparison' or protocol.get('modes') != list(MODES):
        raise ValueError('Not a complete current v16 comparison protocol; older preflight freezes require a new run root')
    if any(protocol.get(k) != v for k, v in comparison_scope(protocol['cases']).items()):
        raise ValueError('Comparison scope differs from the sealed case metadata')
    if digest(protocol['manifest']) != protocol['manifest_sha256']:
        raise ValueError('Preparation manifest changed after freeze')
    for name in ('archive', 'previous_archive'):
        if digest(protocol[name]) != protocol[name + '_sha256']:
            raise ValueError('Release changed after freeze: ' + name)
    if set(protocol['dependency_sha256']) != set(DEPENDENCIES):
        raise ValueError('Incomplete benchmark dependency seal')
    for path_name, expected in protocol['dependency_sha256'].items():
        if digest(ROOT / path_name) != expected:
            raise ValueError('Benchmark dependency changed after freeze: ' + path_name)
    if digest(sys.executable) != protocol['python_binary_sha256']:
        raise ValueError('Python evaluator binary changed after freeze')
    if digest(ROOT / 'official/requirements.txt') != protocol['official_requirements_sha256']:
        raise ValueError('Original dependency contract changed after freeze')
    for name, version in protocol['package_versions'].items():
        if importlib.metadata.version(name) != version:
            raise ValueError('Runtime package version changed after freeze: ' + name)
    for name, case in protocol['cases'].items():
        if any(digest(Path(case['path']) / p) != value for p, value in case['input_sha256'].items()):
            raise ValueError('Task input changed after freeze: ' + name)
        if digest(case['evaluator_path']) != case['evaluator_sha256']:
            raise ValueError('Evaluator binary changed after freeze: ' + name)
    return protocol


def prediction_frame(path, case):
    """Verify CSV against feature-only sample/test and metadata; no y_true load."""
    import numpy as np
    import pandas as pd
    meta, source = case['metadata'], Path(case['path'])
    ids = meta['id_columns']
    test = pd.read_csv(source / 'data/test.csv', dtype={c: str for c in ids})
    sample = pd.read_csv(source / 'data/sample_submission.csv', dtype={c: str for c in ids})
    pred = pd.read_csv(path, dtype={c: str for c in ids})
    if (pred.columns.tolist() != sample.columns.tolist() or len(pred) != len(test)
            or not pred[ids].equals(test[ids]) or pred[ids].duplicated().any()
            or (meta.get('target') and meta['target'] in test)):
        raise ValueError('CSV schema, IDs/order, row count, or label-separation contract failed')
    outputs = [c for c in sample if c not in ids]
    if len(outputs) != 1:
        raise ValueError('Transfer evaluator requires one output column')
    if meta['metric'] == 'macro_f1':
        values = pred[outputs[0]].astype(str)
        if pred[outputs[0]].isna().any() or not values.isin([str(v) for v in meta['class_labels']]).all():
            raise ValueError('Classification predictions contain missing or undeclared classes')
    elif meta['metric'] == 'rmse':
        if not np.isfinite(pred[outputs].to_numpy(dtype=float)).all():
            raise ValueError('Regression predictions contain nonfinite values')
    else:
        raise ValueError('Unsupported transfer metric')
    return pred, test, sample, outputs


def run(args):
    protocol = verify_protocol(args.protocol)
    if args.case not in protocol['cases'] or args.mode not in MODES:
        raise ValueError('Case/mode is not sealed')
    case, settings = protocol['cases'][args.case], protocol['settings']
    adaptive = args.mode == 'adaptive'
    if adaptive and provider_identity(require_key=True) != protocol['provider']:
        raise ValueError('LLM provider identity differs from frozen protocol')
    cpus = subprocess.check_output(['taskset', '-c', args.cpus, sys.executable, '-c',
                                   'import os; print(len(os.sched_getaffinity(0)))'], text=True)
    if int(cpus) != settings['threads']:
        raise ValueError('CPU affinity cardinality must equal sealed thread count')
    root = args.protocol.resolve().parent / 'runs' / args.mode / args.case
    task = root / 'task'
    task.mkdir(parents=True, exist_ok=False)
    archive, archive_sha = mode_archive(protocol, args.mode)
    release = release_files(archive)
    for name in INPUTS:
        (task / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(Path(case['path']) / name, task / name)
    for name, contents in release.items():
        (task / name).write_bytes(contents)
    clean = redactor([os.environ.get('OPENAI_API_KEY', '')])
    env = {k: v for k, v in os.environ.items() if not k.startswith(('FRANKEN_', 'OPENAI_'))}
    if adaptive:
        env.update({k: os.environ[k] for k in ('OPENAI_API_KEY', 'OPENAI_BASE_URL', 'OPENAI_MODEL')})
    env.update(FRANKEN_LLM='1' if adaptive else '0', FRANKEN_SECONDS=str(settings['seconds']),
        FRANKEN_MAX_TRIALS=str(settings['trials']), FRANKEN_THREADS=str(settings['threads']),
        FRANKEN_MEMORY_MB=str(settings['memory_mb']), FRANKEN_SEED=str(settings['seed']),
        FRANKEN_POLICY='portfolio', FRANKEN_LLM_LOOP='adaptive', FRANKEN_LLM_FEATURES='1',
        FRANKEN_LLM_API_FORMAT='chat_completions', FRANKEN_LLM_THINKING='default',
        FRANKEN_LLM_PROVIDER_HEADERS=protocol['provider'].get('provider_headers', 'none'),
        FRANKEN_LLM_MAX_CALLS=str(settings['llm_max_calls']), FRANKEN_LLM_MAX_TOKENS=str(settings['llm_max_tokens']),
        FRANKEN_LLM_CONTEXT_CHARS=str(settings['llm_context_chars']),
        OMP_NUM_THREADS=str(settings['threads']), OPENBLAS_NUM_THREADS=str(settings['threads']), MKL_NUM_THREADS=str(settings['threads']))
    started = time.monotonic()
    write_json(root / 'launch.json', {'started_utc': utc(), 'protocol_sha256': digest(args.protocol),
        'mode': args.mode, 'case': args.case, 'archive_sha256': archive_sha, 'settings': settings, 'cpus': args.cpus})
    code, failure, runtime, report, trials, events, research, work = 2, None, {}, {}, [], [], [], None
    try:
        process = subprocess.Popen(['taskset', '-c', args.cpus, sys.executable, 'solution.py', 'task.md'],
            cwd=task, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
            encoding='utf-8', errors='replace', start_new_session=True)
        def drain():
            with (root / 'launch.log').open('w') as log:
                for line in process.stdout:
                    log.write(clean(line)); log.flush()
        reader = threading.Thread(target=drain, daemon=True)
        reader.start()
        try:
            code = process.wait(timeout=settings['seconds'] + 45)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGTERM)
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait(timeout=5)
            code = 124
        reader.join(timeout=5)
        runtime, report = read_json(task / 'frankenml_runtime.json'), read_json(task / 'frankenml_report.json')
        if not isinstance(runtime, dict) or not isinstance(report, dict):
            raise ValueError('Runtime/report artifacts must be JSON objects')
        work = Path(report.get('run_directory', str(task / 'no_report'))).resolve()
        if not work.is_relative_to(task.resolve()):
            raise ValueError('Report directory escapes this task')
        trials, events = read_json(work / 'trials.json') or [], jsonl(work / 'llm_events.jsonl')
        research = read_json(work / 'research_results.json') or []
        if not all(isinstance(value, list) and all(isinstance(row, dict) for row in value)
                   for value in (trials, events, research)):
            raise ValueError('Trial/event/research artifacts must contain lists of objects')
    except Exception as exc:
        failure = type(exc).__name__ + ': ' + str(exc)
    runtime = runtime if isinstance(runtime, dict) else {}
    report = report if isinstance(report, dict) else {}
    trials = [row for row in trials if isinstance(row, dict)] if isinstance(trials, list) else []
    events = [row for row in events if isinstance(row, dict)] if isinstance(events, list) else []
    research = [row for row in research if isinstance(row, dict)] if isinstance(research, list) else []
    research_fits = []
    if work is not None and work.is_relative_to(task.resolve()):
        for path in sorted((work / 'research_fits').glob('*/evidence.json')):
            try:
                research_fits.append(read_json(path))
            except Exception as exc:
                research_fits.append({'unreadable_artifact': str(path.relative_to(work)),
                                      'error': type(exc).__name__ + ': ' + str(exc)})
    try:
        audit = audit_llm(report, trials, events, args.mode, eligible=True)
    except Exception as exc:
        audit = {'passed': False, 'gates': {'audit_completed': False},
                 'error': type(exc).__name__ + ': ' + str(exc)}
    try:
        research_audit = audit_research(trials, events, research, research_fits, args.mode)
    except Exception as exc:
        research_audit = {'passed': False, 'errors': [{'reason': 'audit_exception',
                          'error': type(exc).__name__ + ': ' + str(exc)}]}
    checks = {'exit_zero': code == 0, 'run_artifacts_readable': failure is None,
        'wall_budget': time.monotonic() - started <= settings['seconds'] + 45,
        'source_hashes_match_archive': all((task / n).is_file() and (task / n).read_bytes() == b for n, b in release.items()),
        'inputs_match_protocol': all((task / n).is_file() and digest(task / n) == case['input_sha256'][n] for n in INPUTS),
        'submission_verified': runtime.get('submission_verified') is True,
        'full_refit_complete': runtime.get('submission_provenance', {}).get('full_refit_complete') is True,
        'runtime_csv_hash_matches': ((task / 'submission.csv').is_file() and
            runtime.get('submission_provenance', {}).get('csv_sha256') == digest(task / 'submission.csv')),
        'task_type_matches': report.get('task_type') == case['metadata']['task_type'],
        'metric_matches': report.get('metric') == case['metadata']['metric'], 'llm_mode_evidence': audit['passed'],
        'research_provenance': research_audit['passed']}
    try:
        prediction_frame(task / 'submission.csv', case)
        checks['csv_contract'] = True
    except Exception as exc:
        checks['csv_contract'] = False
        failure = (failure + '; ' if failure else '') + type(exc).__name__ + ': ' + str(exc)
    for name, value in [('report.json', report), ('runtime.json', runtime), ('trials.json', trials),
                        ('llm_events.json', events), ('llm_audit.json', audit), ('research_results.json', research),
                        ('research_audit.json', research_audit)]:
        write_json(root / name, value, clean)
    if work is not None and work.is_relative_to(task.resolve()):
        for name in ('selection.json', 'refits.json', 'experiment_ledger.json'):
            if (work / name).is_file():
                write_json(root / name, read_json(work / name), clean)
        write_json(root / 'research_fit_evidence.json', research_fits, clean)
    receipt = {'completed': True, 'completed_utc': utc(), 'protocol_sha256': digest(args.protocol),
        'mode': args.mode, 'case': args.case, 'archive_sha256': archive_sha,
        'submission_sha256': digest(task / 'submission.csv') if (task / 'submission.csv').is_file() else None,
        'outer_labels_opened': False}
    result = {**receipt, 'returncode': code, 'wall_seconds': round(time.monotonic() - started, 3),
        'evaluation_scope': protocol['case_evaluation_scope'][args.case],
        'checks': checks, 'passed_pre_outer': all(checks.values()), 'llm_audit': audit, 'report': report,
        'runtime': runtime, 'research_action_count': len(research), 'research_audit': research_audit,
        'research_validation_actions_requested': sum(r.get('tool') == 'validate_recipe_pair' and not r.get('cached_from')
                                                     for r in research),
        'research_fits_completed': sum(isinstance(r, dict) and r.get('training_completed') is True for r in research_fits),
        'failure_diagnostics': {'run_error': failure, 'failed_checks': [k for k, v in checks.items() if not v],
            'failed_llm_gates': [k for k, v in audit.get('gates', {}).items() if not v],
            'failed_trials': [{'trial_id': r.get('trial_id'), 'status': r.get('status'), 'failure': r.get('failure'),
                               'error': str(r.get('error', ''))[-1200:]} for r in trials if r.get('status') != 'ok'],
            'api_errors': [{k: e.get(k) for k in ('call', 'purpose', 'http_status', 'exception_type', 'error', 'elapsed_seconds')}
                           for e in events if e.get('event') == 'response' and e.get('status') != 'ok']}}
    write_json(root / 'prediction_freeze.json', receipt, clean)
    write_json(root / 'result.json', result, clean)
    print(json.dumps({k: result[k] for k in ('case', 'mode', 'returncode', 'passed_pre_outer', 'wall_seconds')}))
    return 0 if result['passed_pre_outer'] else 1


def completed_runs(protocol_path, protocol):
    """This whole-suite barrier must run before the first np.load of labels."""
    root, protocol_sha = Path(protocol_path).resolve().parent, digest(protocol_path)
    results = {}
    for name in protocol['cases']:
        for mode in MODES:
            directory = root / 'runs' / mode / name
            result, receipt = read_json(directory / 'result.json'), read_json(directory / 'prediction_freeze.json')
            expected = {'completed': True, 'protocol_sha256': protocol_sha, 'mode': mode, 'case': name,
                        'archive_sha256': mode_archive(protocol, mode)[1], 'outer_labels_opened': False}
            if any(result.get(k) != v or receipt.get(k) != v for k, v in expected.items()):
                raise ValueError('All sealed modes/cases must finish before evaluation: ' + mode + '/' + name)
            sha = result.get('submission_sha256')
            prediction = directory / 'task/submission.csv'
            if receipt.get('submission_sha256') != sha:
                raise ValueError('Prediction receipt mismatch: ' + mode + '/' + name)
            if sha:
                if not prediction.is_file() or digest(prediction) != sha:
                    raise ValueError('Frozen prediction changed: ' + mode + '/' + name)
            elif prediction.exists() or result.get('passed_pre_outer'):
                raise ValueError('Prediction lacks a completion hash: ' + mode + '/' + name)
            results[(name, mode)] = result
    return results


def metric_values(meta, truth, prediction, train, test):
    if meta['metric'] != 'macro_f1':
        return score_values(meta, truth, prediction, train, test)
    import numpy as np
    from sklearn.metrics import accuracy_score, f1_score
    labels = [str(c) for c in meta['class_labels']]
    y, p = np.asarray(truth).astype(str).reshape(-1), np.asarray(prediction).astype(str).reshape(-1)
    if len(set(labels)) != len(labels) or len(y) != len(p) or not set(y) <= set(labels) or not set(p) <= set(labels):
        raise ValueError('Macro F1 requires aligned declared class labels')
    return {'macro_f1': float(f1_score(y, p, labels=labels, average='macro', zero_division=0)),
            'accuracy': float(accuracy_score(y, p)),
            'weighted_f1': float(f1_score(y, p, labels=labels, average='weighted', zero_division=0))}


def evaluate(args):
    import numpy as np
    import pandas as pd
    protocol = verify_protocol(args.protocol)
    root, destination = args.protocol.resolve().parent, args.protocol.resolve().parent / 'comparison.json'
    if destination.exists():
        raise FileExistsError('Outer scores are immutable; read the existing comparison')
    results = completed_runs(args.protocol, protocol)
    # Exclusive claim precedes label access. A crashed evaluation keeps this
    # receipt and its progress, never silently scores an already seen case again.
    with (root / 'evaluation_started.json').open('x') as handle:
        json.dump({'started_utc': utc(), 'protocol_sha256': digest(args.protocol),
                   'all_runs_completed_before_labels': True}, handle)
    rows = []
    for name, case in protocol['cases'].items():
        meta, source = case['metadata'], Path(case['path'])
        entry = {'case': name, 'task_type': meta['task_type'], 'metric': meta['metric'], 'modes': {},
                 'evaluation_scope': protocol['case_evaluation_scope'][name]}
        case_error = None
        try:
            train = pd.read_csv(source / 'data/train.csv', dtype={c: str for c in meta['id_columns']})
            with np.load(case['evaluator_path'], allow_pickle=False) as labels:
                truth, expected_ids = labels['y_true'], labels['row_ids'].astype(str)
        except Exception as exc:
            case_error = type(exc).__name__ + ': ' + str(exc)
        for mode in MODES:
            result, scores, error = results[(name, mode)], {}, case_error
            if error is None:
                try:
                    path = root / 'runs' / mode / name / 'task/submission.csv'
                    pred, test, sample, outputs = prediction_frame(path, case)
                    if not np.array_equal(test[meta['id_columns'][0]].astype(str), expected_ids):
                        raise ValueError('Evaluator IDs differ from frozen test row order')
                    scores = metric_values(meta, truth, pred[outputs].to_numpy(), train, test)
                except Exception as exc:
                    error = type(exc).__name__ + ': ' + str(exc)
            entry['modes'][mode] = {'passed': result['passed_pre_outer'] and error is None,
                'outer_metrics': scores, 'error': error, 'wall_seconds': result['wall_seconds'],
                'split_hash': result['report'].get('split_hash'), 'llm_audit': result['llm_audit'],
                'research_action_count': result.get('research_action_count', 0),
                'failure_diagnostics': result.get('failure_diagnostics', {})}
            write_json(root / 'evaluation_progress.json', {'completed_cases': rows, 'current_case': entry})
        off, on, previous = [entry['modes'][m] for m in ('offline', 'adaptive', 'previous_offline')]
        entry['same_inner_split'] = off['split_hash'] is not None and off['split_hash'] == on['split_hash']
        metric, sign = meta['metric'], -1 if meta['metric'] == 'rmse' else 1
        for left, right, title in ((on, off, 'adaptive_vs_offline'), (off, previous, 'offline_vs_previous'),
                                   (on, previous, 'adaptive_vs_previous')):
            if metric in left['outer_metrics'] and metric in right['outer_metrics']:
                entry[title + '_utility_gain'] = sign * (left['outer_metrics'][metric] - right['outer_metrics'][metric])
        rows.append(entry)
    suite = {'all_modes_valid': all(m['passed'] for r in rows for m in r['modes'].values()),
             'same_current_inner_splits': all(r['same_inner_split'] for r in rows),
             'all_runs_completed_before_outer': True}
    comparison = {'protocol_sha256': digest(args.protocol), 'evaluated_utc': utc(),
        'archive_sha256': protocol['archive_sha256'], 'previous_archive_sha256': protocol['previous_archive_sha256'],
        'suite_gates': suite, 'passed': all(suite.values()), 'cases': rows,
        'independent_references': False, 'quality_gain_required': False,
        **{k: protocol[k] for k in ('evaluation_scope', 'case_evaluation_scope', 'selection_rule', 'limitations')}}
    write_json(destination, comparison)
    print(json.dumps({'comparison': str(destination), 'passed': comparison['passed'], 'suite_gates': suite}))
    return 0 if comparison['passed'] else 1


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    p = commands.add_parser('freeze')
    p.add_argument('--manifest', type=Path, default=ROOT / 'experiments/v16_transfer/data_manifest.json')
    p.add_argument('--archive', type=Path, required=True)
    p.add_argument('--previous-archive', type=Path, default=ROOT / 'submissions/frankenml_solution_v15_flat.zip')
    p.add_argument('--case', type=Path, action='append')
    p.add_argument('--output-root', type=Path, default=ROOT / 'experiments/v16_transfer/agents')
    for name, default in [('seconds', 900), ('trials', 24), ('threads', 4), ('memory-mb', 8192),
                          ('seed', 20261025), ('llm-max-calls', 8), ('llm-max-tokens', 32000), ('llm-context-chars', 18000)]:
        p.add_argument('--' + name, type=int, default=default)
    p = commands.add_parser('run')
    p.add_argument('--protocol', type=Path, required=True)
    p.add_argument('--case', required=True)
    p.add_argument('--mode', choices=MODES, required=True)
    p.add_argument('--cpus', default='0-3')
    p = commands.add_parser('evaluate')
    p.add_argument('--protocol', type=Path, required=True)
    p = commands.add_parser('validate')
    p.add_argument('--protocol', type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        if args.command == 'validate':
            protocol = verify_protocol(args.protocol)
            print(json.dumps({'valid': True, 'cases': list(protocol['cases']), 'outer_labels_opened': False}))
            return 0
        return {'freeze': freeze, 'run': run, 'evaluate': evaluate}[args.command](args)
    except Exception as exc:
        print(redactor([os.environ.get('OPENAI_API_KEY', '')])(json.dumps(
            {'error': type(exc).__name__, 'message': str(exc)})), file=sys.stderr)
        return 2


if __name__ == '__main__':
    raise SystemExit(main())
