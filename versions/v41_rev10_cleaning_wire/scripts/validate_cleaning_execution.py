"""Four exact-archive TRAIN-only checks of the captured cleaning wire intent.

No search, API, holdout access or selection change. Raw cached frames are
independently reconstructed before any fit; the old candidate is never reused.
"""
from pathlib import Path
import argparse, copy, datetime, hashlib, json, os, pickle, resource
import shutil, signal, subprocess, sys, time, zipfile

ROOT = Path(__file__).resolve().parents[3]
PRIOR = ROOT / 'versions/v41_rev8_temporal_admission/validation/valid_lag_exactzip_001'
PARENT_ARCHIVE = ROOT / 'submissions/frankenml_solution_v41_rev9_openrouter_reasoning_candidate_flat.zip'
PARENT_SHA = '1ac820824b978dd40994eba2eae8435daf642466d9e82f30d360920c83e62f16'
SPECS = [('regression_temporal_01', 'temporal_01_candidate', False),
         ('regression_temporal_02', 'temporal_02_candidate', False),
         ('regression_primary', 'primary_candidate', False),
         ('regression_full_refit', 'refit_full_train', True)]

def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def pin(p): return {'path': str(Path(p).resolve()), 'sha256': sha(p)}
def write(p, x):
    with Path(p).open('x') as f:
        json.dump(x, f, ensure_ascii=False, indent=2, allow_nan=False); f.write('\n')
def identity(pid):
    try:
        s = Path('/proc', str(pid), 'stat').read_text(); a = s[s.rfind(')') + 2:].split()
        return {'pid': pid, 'start_ticks': a[19], 'state': a[0],
                'boot_id': Path('/proc/sys/kernel/random/boot_id').read_text().strip(),
                'namespace': os.readlink(f'/proc/{pid}/ns/pid')}
    except (FileNotFoundError, ProcessLookupError): return None
def same(x):
    y = identity(x['pid'])
    return y is not None and all(y[k] == x[k] for k in ('pid', 'start_ticks', 'boot_id', 'namespace'))
def worker_limits():
    os.sched_setaffinity(0, {15})
    resource.setrlimit(resource.RLIMIT_AS, (8192 * 1024**2,) * 2)

def run(args):
    archive, replay, out = Path(args.archive).resolve(), Path(args.replay).resolve(), Path(args.output).resolve()
    assert sha(archive) == args.archive_sha256 and sha(PARENT_ARCHIVE) == PARENT_SHA
    proof = json.loads((replay / 'summary.json').read_text())
    assert proof['status'] == 'PASS' and proof['candidate_sha256'] == args.archive_sha256
    out.mkdir(parents=True, exist_ok=False)
    os.sched_setaffinity(0, {15}); os.nice(max(0, 19 - os.getpriority(os.PRIO_PROCESS, 0)))
    actor = identity(os.getpid())
    assert actor['namespace'] == 'pid:[4026532217]' and Path('/proc/1/comm').read_text().strip() == 'systemd'
    for k in list(os.environ):
        if any(s in k.upper() for s in ('API_KEY', 'AUTHORIZATION', 'CREDENTIAL', 'TOKEN')): os.environ.pop(k, None)
    os.environ.update(OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1',
                      NUMEXPR_NUM_THREADS='1', PYTHONDONTWRITEBYTECODE='1')
    source = out / 'exact_zip'; source.mkdir()
    with zipfile.ZipFile(archive) as z:
        assert len(z.namelist()) == 57 and all(Path(n).name == n and n.endswith('.py') for n in z.namelist())
        inventory = {n: hashlib.sha256(z.read(n)).hexdigest() for n in z.namelist()}; z.extractall(source)
    with zipfile.ZipFile(PARENT_ARCHIVE) as z:
        prior_inventory = {n: hashlib.sha256(z.read(n)).hexdigest() for n in z.namelist()}
    assert set(inventory) == set(prior_inventory)
    assert [n for n in sorted(inventory) if inventory[n] != prior_inventory[n]] == ['frankenml_llm.py']
    stop = ROOT / 'experiments/v41_rev4_three_hour_20261025/live_tracing/fail_stop_retired.json'
    retirement = json.loads(stop.read_text()); assert retirement['all_owned_processes_retired'] and not retirement['remaining']
    for item in retirement['owned_processes']:
        # Watcher-owned identities are flat records, never process-name matches.
        assert not same(item), item
    sys.path.insert(0, str(source))
    import numpy as np
    import pandas as pd
    import psutil
    from frankenml_context import RECIPE_KEYS
    from frankenml_candidates import effective_config
    from frankenml_data import _metadata, _dtype, _CATEGORY_TYPES, _TEXT_TYPES
    from frankenml_models import predict_bundle
    from frankenml_metrics import score_predictions
    from frankenml_validation import secondary_splits, summarize_paired_folds
    from frankenml_submission_state import fit_capacity_incomplete
    from frankenml_stacking import _check_fit
    from frankenml_threads import safe_threadpool_limits
    candidate = json.loads((replay / 'accepted_candidate.json').read_text())
    counterpart = json.loads((replay / 'canonical_location_counterpart.json').read_text())
    recipe = lambda c: {k: c[k] for k in sorted(RECIPE_KEYS) if k in c}
    assert recipe(candidate) == recipe(counterpart)
    assert effective_config(candidate, task_type='regression', metric='rmse') == effective_config(counterpart, task_type='regression', metric='rmse')
    assert candidate['parent_id'] == 't006_09f394ff' and candidate['target_transform'] == 'log1p'
    assert candidate['features']['temporal_history'] == {'time_column': 'Year_Factor',
        'keys': [['floor_area', 'building_class', 'State_Factor', 'facility_type']], 'smoothing': 2.0}
    assert candidate['cleaning']['method'] == 'iqr' and candidate['cleaning']['action'] == 'downweight'
    assert candidate['cleaning']['max_fraction'] == .05
    prior_plan = json.loads((PRIOR / 'plan.json').read_text())
    for k in ('train', 'dictionary', 'split'):
        assert sha(prior_plan[k]['path']) == prior_plan[k]['sha256']
    metadata = _metadata(pd.read_csv(prior_plan['dictionary']['path'], dtype=str, keep_default_na=False))
    dtypes = {k: object for k, v in metadata.items() if _dtype(v) in _CATEGORY_TYPES | _TEXT_TYPES and k != 'id'}
    frame = pd.read_csv(prior_plan['train']['path'], encoding='utf-8-sig', low_memory=False, dtype=dtypes, converters={'id': str})
    X, y = frame.drop(columns=['id', 'site_eui']), frame.site_eui.to_numpy(dtype=float)
    with np.load(prior_plan['split']['path'], allow_pickle=False) as z: tr, va = z['train_idx'], z['valid_idx']
    events = Path(prior_plan['split']['path']).parent / 'events.jsonl'
    loaded = next(json.loads(line) for line in events.read_text().splitlines() if json.loads(line).get('event') == 'task_loaded')
    folds, meta = secondary_splits(X, y, 'regression', tr, va, loaded['validation'], 20261028, max_folds=2, groups=None, cv=False)
    assert [f['split_hash'] for f in folds] == [f['split_hash'] for f in prior_plan['folds']]
    indices = [(folds[0]['train_idx'], folds[0]['valid_idx']), (folds[1]['train_idx'], folds[1]['valid_idx']),
               (tr, va), (np.arange(len(X)), None)]
    fixture_checks = []
    for (name, prior_name, full), (ti, vi) in zip(SPECS, indices):
        path = PRIOR / prior_name / 'input.pkl'
        with path.open('rb') as f: data = pickle.load(f)
        assert data['X_train'].equals(X.iloc[ti]) and np.array_equal(data['y_train'], y[ti])
        assert (data['X_valid'] is None and data['y_valid'] is None) if full else (
            data['X_valid'].equals(X.iloc[vi]) and np.array_equal(data['y_valid'], y[vi]))
        query = X.iloc[np.linspace(0, len(X) - 1, 512, dtype=int)] if full else X.iloc[vi]
        assert data['X_test'].equals(query)
        fixture_checks.append({'name': name, 'input': pin(path), 'raw_frame_equal_to_pinned_train': True,
            'raw_columns': list(X.columns), 'train_rows': len(ti), 'valid_rows': 0 if vi is None else len(vi),
            'train_periods': sorted(X.iloc[ti].Year_Factor.unique().tolist()),
            'valid_periods': [] if vi is None else sorted(X.iloc[vi].Year_Factor.unique().tolist())})
    del frame, X, y, data
    plan = {'schema': 'v41_rev10_cleaning_execution_plan_v1', 'candidate_archive': pin(archive), 'candidate_sha256': args.archive_sha256,
        'source_sha256': inventory, 'script': pin(__file__), 'actor': actor, 'replay_proof': pin(replay / 'summary.json'),
        'accepted_candidate': pin(replay / 'accepted_candidate.json'), 'canonical_location_counterpart': pin(replay / 'canonical_location_counterpart.json'),
        'canonical_recipe_identity_equal': True, 'fixtures': fixture_checks, 'prior_plan': pin(PRIOR / 'plan.json'),
        'prior_summary': pin(PRIOR / 'summary.json'), 'source_data': [prior_plan[k] for k in ('train', 'dictionary', 'split')],
        'retirement_rechecked': pin(stop), 'cpu_pool': [15], 'threads': 1, 'nice': 19,
        'sampled_aggregate_rss_limit_mib': 8192, 'worker_address_space_mib': 8192,
        'worker_hard_limit_seconds': 90, 'suite_hard_limit_seconds': 360,
        'refit_capacity_rule': 'Fresh primary measured best_iteration, no selection or hyperparameter search.',
        'scope': 'All worker query rows come from pinned TRAIN; cached frames contain no fitted temporal/lag/residual transforms. Candidate is replaced entirely by the production replay of the captured cleaning intent.',
        'api_calls': 0, 'external_data_read': False, 'new_selection_performed': False}
    write(out / 'plan.json', plan); plan_sha = sha(out / 'plan.json')
    rows, workers, failure = [], [], None
    started = time.monotonic()
    try:
        for name, prior_name, full in SPECS:
            case = out / name; case.mkdir(); shutil.copyfile(PRIOR / prior_name / 'input.pkl', case / 'input.pkl')
            request = json.loads((PRIOR / prior_name / 'request.json').read_text())
            request.update(candidate=copy.deepcopy(candidate), work_dir=str(case), package_root=str(source), max_seconds=60, save_model=True)
            if full:
                primary = next(r for r in rows if r['name'] == 'regression_primary')
                request['candidate']['params']['best_iteration'] = primary['best_iteration']
            write(case / 'request.json', request)
            row = {'name': name, 'status': 'FAIL', 'fit_completed': False, 'full_refit_complete': False,
                   'reload_prediction_equal': False, 'finite_predictions': False, 'refit': full, 'request': pin(case / 'request.json')}
            rows.append(row); tic = time.monotonic(); owned = []
            env = os.environ.copy(); env['PYTHONPATH'] = str(source); (case / 'tmp').mkdir()
            env.update(TMPDIR=str(case / 'tmp'), TMP=str(case / 'tmp'), TEMP=str(case / 'tmp'))
            with (case / 'stdout.log').open('w') as stdout, (case / 'stderr.log').open('w') as stderr:
                proc = subprocess.Popen([sys.executable, '-B', '-m', 'frankenml_worker', str(case / 'request.json')],
                    cwd=case, env=env, stdout=stdout, stderr=stderr, preexec_fn=worker_limits)
                first = identity(proc.pid); assert first; owned.append(first); workers.append(first)
                write(case / 'process_started.json', {'identity': first})
                try:
                    while proc.poll() is None:
                        try: descendants = psutil.Process(proc.pid).children(recursive=True)
                        except psutil.NoSuchProcess:
                            if proc.poll() is not None: break
                            raise
                        for child in descendants:
                            found = identity(child.pid)
                            if found and not any(x['pid'] == found['pid'] for x in owned): owned.append(found); workers.append(found)
                        rss = psutil.Process(os.getpid()).memory_info().rss
                        for item in owned:
                            if same(item):
                                try: rss += psutil.Process(item['pid']).memory_info().rss
                                except psutil.NoSuchProcess: pass
                        if rss > 8192 * 1024**2: raise RuntimeError('sampled_aggregate_memory_limit')
                        if time.monotonic() - tic > 90 or time.monotonic() - started > 360: raise TimeoutError('bounded_validation_deadline')
                        time.sleep(.05)
                    code = proc.wait()
                finally:
                    if same(first):
                        os.kill(first['pid'], signal.SIGSTOP)
                        try:
                            for child in psutil.Process(proc.pid).children(recursive=True):
                                found = identity(child.pid)
                                if found and not any(x['pid'] == found['pid'] for x in owned): owned.append(found); workers.append(found)
                        except psutil.NoSuchProcess: pass
                    for item in reversed(owned):
                        if same(item):
                            try:
                                os.kill(item['pid'], signal.SIGTERM); os.kill(item['pid'], signal.SIGCONT)
                            except ProcessLookupError: pass
                    try: proc.wait(timeout=3)
                    except subprocess.TimeoutExpired:
                        for item in reversed(owned):
                            if same(item): os.kill(item['pid'], signal.SIGKILL)
                        proc.wait(timeout=10)
                    absent = all(not same(item) for item in owned)
                    write(case / 'process_retired.json', {'identities': owned, 'all_owned_processes_absent': absent, 'returncode': proc.returncode})
                    assert absent
            row.update(returncode=code, wall_seconds=time.monotonic() - tic)
            assert code == 0, 'Worker failure; raw local stderr preserved'
            result = json.loads((case / 'result.json').read_text())
            assert not fit_capacity_incomplete(result['metadata'])
            assert all(result['isolation'].get(k) for k in ('sandboxed', 'filesystem_isolated', 'network_isolated'))
            with (case / 'input.pkl').open('rb') as f: data = pickle.load(f)
            with (case / 'model.pkl').open('rb') as f: model = pickle.load(f)
            assert result['actual_training_rows'] == len(data['y_train'])
            assert result['actual_validation_rows'] == (0 if full else len(data['y_valid']))
            cleaning = result['metadata']['training_cleaning']
            assert cleaning['config'] == candidate['cleaning'] and cleaning['method'] == 'iqr'
            assert cleaning['scope'] == 'supplied_training_rows_only' and cleaning['input_rows'] == len(data['y_train'])
            assert cleaning['detector_uses_target'] is False and cleaning['validation_or_test_rows_filtered'] is False
            assert cleaning['removed_rows'] == 0 and cleaning['kept_rows'] == len(data['y_train'])
            assert model.target_transform == 'log1p' and model.target_baseline == ''
            assert model.supervised_features.config == candidate['features']['temporal_history']
            assert result['metadata']['history_support']['warm_training_rows'] == 0 if name == 'regression_temporal_01' else result['metadata']['history_support']['warm_training_rows'] > 0
            with np.load(case / 'predictions.npz', allow_pickle=False) as z:
                prediction = z['test_pred']
                with safe_threadpool_limits(limits=1): reloaded = predict_bundle(model, data['X_test'])
                assert np.array_equal(prediction, reloaded) and np.isfinite(prediction).all()
                if not full: row['score'] = float(score_predictions(data['y_valid'], z['valid_pred'], 'rmse', 0)); row['metric'] = 'rmse'
            if full:
                _check_fit({**result, 'model': model}, request['candidate'], len(data['y_train']))
                row['full_refit_complete'] = True
            row.update(status='PASS', fit_completed=True, reload_prediction_equal=True, finite_predictions=True,
                best_iteration=result['best_iteration'], training_rows=result['actual_training_rows'], validation_rows=result['actual_validation_rows'],
                fit_seconds=result['fit_seconds'], worker_elapsed_seconds=result['worker_elapsed_seconds'],
                training_cleaning=result['metadata'].get('training_cleaning'), history_support=result['metadata'].get('history_support'),
                actual_worker_isolation=result['isolation'], result=pin(case / 'result.json'), saved_model=pin(case / 'model.pkl'))
            write(case / 'check.json', row)
            print(json.dumps({k: row.get(k) for k in ('name', 'status', 'score', 'wall_seconds', 'best_iteration', 'full_refit_complete')}), flush=True)
            del data, model, prediction, reloaded
        assert sha(out / 'plan.json') == plan_sha and inventory == {p.name: sha(p) for p in source.glob('*.py')}
    except Exception as exc: failure = {'error_type': type(exc).__name__, 'reason': str(exc)}
    quality = {'status': 'not_assessed'}
    if failure is None:
        historical = {r['name']: r for r in json.loads((PRIOR / 'summary.json').read_text())['cases']}
        current_rows, historical_rows = [], []
        for i, fold in enumerate(folds, 1):
            base = {'fold_id': fold['fold_id'], 'split_hash': fold['split_hash'], 'status': 'ok', 'metric': 'rmse'}
            current_rows.append({**base, 'score': rows[i - 1]['score']})
            historical_rows.append({**base, 'score': historical[f'temporal_{i:02d}_anchor']['rmse']})
        quality = {'paired_development_summary': summarize_paired_folds(current_rows, historical_rows),
            'all_window_nonworse_predicate': all(a['score'] <= b['score'] + 1e-12 for a, b in zip(current_rows, historical_rows)),
            'anchor_is_historical': True, 'anchor_source': pin(PRIOR / 'summary.json'),
            'full_agent_selection_or_terminal_qualification_assessed': False,
            'note': 'Same raw TRAIN arrays and byte-identical execution modules; no new anchor fits. Functional PASS never overrides a quality rejection.'}
    summary = {'schema': 'v41_rev10_cleaning_execution_validation_v1',
        'status': 'PASS' if failure is None and len(rows) == 4 and all(r['status'] == 'PASS' for r in rows) else 'FAIL',
        'candidate_sha256': args.archive_sha256, 'source_sha256': inventory, 'actor': actor, 'workers': workers, 'cases': rows,
        'physical_base_fits': sum(r['fit_completed'] for r in rows), 'full_refits': sum(r['full_refit_complete'] for r in rows),
        'temporal_windows': sum(r['name'].startswith('regression_temporal') and r['fit_completed'] for r in rows),
        'primary_cases': sum(r['name'].endswith('_primary') and r['fit_completed'] for r in rows),
        'canonical_recipe_identity_equal': True, 'failure': failure, 'wall_seconds': time.monotonic() - started,
        'api_calls': 0, 'external_data_read': False, 'original_task_processes_modified': False,
        'new_model_selection_performed': False, 'external_goal_assessed': False, 'quality_diagnostics': quality,
        'evidence_files': [pin(out / 'plan.json'), pin(replay / 'summary.json'), *[pin(out / r['name'] / 'check.json') for r in rows if (out / r['name'] / 'check.json').exists()]]}
    write(out / 'summary.json', summary); print(json.dumps({'summary': pin(out / 'summary.json'), 'status': summary['status']}), flush=True)
    return 0 if summary['status'] == 'PASS' else 1

def finalize(args):
    out = Path(args.output).resolve(); summary = json.loads((out / 'summary.json').read_text())
    identities = [summary['actor'], *summary['workers']]; remaining = [i for i in identities if same(i)]
    assert not remaining
    write(out / 'process_retired.json', {'schema': 'v41_rev10_validation_retirement_v1', 'status': 'PASS',
        'candidate_sha256': summary['candidate_sha256'], 'summary_sha256': sha(out / 'summary.json'), 'source_summary': pin(out / 'summary.json'),
        'identities': identities, 'remaining': [], 'no_owned_validation_workers_remaining': True,
        'all_owned_validation_workers_retired': True, 'original_task_processes_modified': False,
        'observed_host': identity(os.getpid()), 'created_utc': datetime.datetime.now(datetime.timezone.utc).isoformat()})
    print(json.dumps(pin(out / 'process_retired.json')))

if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('action', choices=['run', 'finalize'])
    p.add_argument('--archive'); p.add_argument('--archive-sha256'); p.add_argument('--replay'); p.add_argument('--output', required=True)
    a = p.parse_args()
    if a.action == 'run': raise SystemExit(run(a))
    finalize(a)
