"""Bounded real execution of two fresh production-accepted Planner decisions.

This helper makes no API calls and performs no model selection. All fit/query
rows are reconstructed from pinned TRAIN data; prior output predictions are not
read or reused. A nontraining tool decision is reported without forcing a model.
"""
from pathlib import Path
import argparse, copy, datetime, hashlib, importlib.util, json, os, pickle
import resource, signal, subprocess, sys, time, zipfile

ROOT = Path(__file__).resolve().parents[3]
PARENT = ROOT / 'submissions/frankenml_solution_v41_rev17_empty_decision_wire_candidate_flat.zip'
PARENT_SHA = '1976ce96782f9aaa23268a1ecf65fabbd81a8e381e050e84159806035b93ed16'
REG = ROOT / 'versions/v41_rev8_temporal_admission/validation/valid_lag_exactzip_001'
CLASS_PLAN = ROOT / 'versions/v41_semantic_admission/validation/rev4_actual_001/execution_admission_exactzip_001/plan.json'
PRIOR_RUN = ROOT / 'experiments/v41_rev12_three_hour_20261025'
CASE_IDS = {'regression': 'regression_latest_measured_context',
            'classification': 'classification_citation_failure_context'}
CAPACITY_KEYS = {'catboost': 'iterations', 'lightgbm': 'n_estimators', 'xgboost': 'n_estimators',
    'extra_trees': 'n_estimators', 'histgb': 'max_iter', 'tabm': 'max_epochs',
    'anomaly_ensemble': 'n_estimators', 'isolation_forest': 'n_estimators',
    'lightgbm_ranker': 'n_estimators', 'catboost_ranker': 'iterations'}


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''): digest.update(block)
    return digest.hexdigest()


def pin(path): return {'path': str(Path(path).resolve()), 'sha256': sha(path)}
def read(path): return json.loads(Path(path).read_text())


def write(path, value):
    with Path(path).open('x') as stream:
        json.dump(value, stream, indent=2, ensure_ascii=False, allow_nan=False); stream.write('\n')


def checked(record):
    path = Path(record['path']).resolve()
    if sha(path) != record['sha256']: raise ValueError('Bound evidence changed: ' + str(path))
    return path


def identity(pid):
    try:
        raw = Path('/proc', str(pid), 'stat').read_text(); parts = raw[raw.rfind(')') + 2:].split()
        return {'pid': pid, 'start_ticks': parts[19], 'state': parts[0],
            'boot_id': Path('/proc/sys/kernel/random/boot_id').read_text().strip(),
            'namespace': os.readlink(f'/proc/{pid}/ns/pid')}
    except (FileNotFoundError, ProcessLookupError): return None


def same(expected):
    actual = identity(expected['pid'])
    return actual is not None and all(actual[k] == expected[k] for k in ('pid', 'start_ticks', 'boot_id', 'namespace'))


def safe_signal(expected, signum):
    handle = None
    try:
        handle = os.pidfd_open(expected['pid'], 0)
        if same(expected): signal.pidfd_send_signal(handle, signum, None, 0)
    except ProcessLookupError: pass
    finally:
        if handle is not None: os.close(handle)


def worker_limits():
    os.sched_setaffinity(0, {15})
    resource.setrlimit(resource.RLIMIT_AS, (8192 * 1024**2,) * 2)


def retire(proc, owned, workers, psutil):
    # Freeze the root before the last descendant census; signal exact pidfds.
    first = owned[0]
    if same(first):
        safe_signal(first, signal.SIGSTOP)
        try:
            for child in psutil.Process(proc.pid).children(recursive=True):
                found = identity(child.pid)
                if found and not any(x['pid'] == found['pid'] for x in owned):
                    owned.append(found); workers.append(found)
        except psutil.NoSuchProcess: pass
    for item in reversed(owned):
        if same(item): safe_signal(item, signal.SIGKILL)
    proc.wait(timeout=10)
    until = time.monotonic() + 5
    while any(same(x) for x in owned) and time.monotonic() < until: time.sleep(.05)
    return [x for x in owned if same(x)]


def prior_retirement():
    path = PRIOR_RUN / 'live_tracing/fail_stop_retired.json'; value = read(path)
    assert value['all_owned_processes_retired'] is True and value['remaining'] == []
    watcher = PRIOR_RUN / 'live_tracing/registration.json'
    identities = value['owned_processes'] + [read(watcher)['process']]
    assert not any(same(row) for row in identities), 'Previous run/watcher still present'
    return {'retirement': pin(path), 'watcher_registration': pin(watcher), 'identities': identities}


def source_inventory(archive, count=58):
    with zipfile.ZipFile(archive) as z:
        names = z.namelist()
        assert len(names) == len(set(names)) == count and all(Path(n).name == n and n.endswith('.py') for n in names)
        return {n: hashlib.sha256(z.read(n)).hexdigest() for n in names}


def prepare_inputs(out):
    """Reconstruct raw Engine-equivalent TRAIN frames, not cached transforms."""
    import numpy as np
    import pandas as pd
    from frankenml_data import _metadata, _dtype, _CATEGORY_TYPES, _TEXT_TYPES
    from frankenml_validation import secondary_splits
    fixtures, sources, folds = [], [], []
    for task, path, target in [('regression', REG / 'plan.json', 'site_eui'),
                               ('classification', CLASS_PLAN, 'attack_cat')]:
        prior = read(path); sources.append(pin(path))
        for key in ('train', 'dictionary', 'split'): checked(prior[key]); sources.append(prior[key])
        metadata = _metadata(pd.read_csv(prior['dictionary']['path'], dtype=str, keep_default_na=False))
        dtypes = {k: object for k, value in metadata.items() if _dtype(value) in _CATEGORY_TYPES | _TEXT_TYPES and k != 'id'}
        frame = pd.read_csv(prior['train']['path'], encoding='utf-8-sig', low_memory=False,
                            dtype=dtypes, converters={'id': str})
        X = frame.drop(columns=['id', target])
        if task == 'classification':
            y, classes = pd.factorize(frame[target], sort=True)
            for col in X:
                if _dtype(metadata.get(col, {})) in _CATEGORY_TYPES: X[col] = X[col].astype('category')
            count = len(classes)
        else: y, count = frame[target].to_numpy(dtype=float), 0
        with np.load(prior['split']['path'], allow_pickle=False) as split:
            train, valid = split['train_idx'], split['valid_idx']
        cases = []
        if task == 'regression':
            events_path = Path(prior['split']['path']).parent / 'events.jsonl'
            loaded = next(x for x in map(json.loads, events_path.read_text().splitlines()) if x.get('event') == 'task_loaded')
            folds, _ = secondary_splits(X, y, task, train, valid, loaded['validation'], 20261028,
                                        max_folds=2, groups=None, cv=False)
            assert [x['split_hash'] for x in folds] == [x['split_hash'] for x in prior['folds']]
            cases += [(f'regression_temporal_{i:02d}', fold['train_idx'], fold['valid_idx'], False,
                       {'fold_id': fold['fold_id'], 'split_hash': fold['split_hash']}) for i, fold in enumerate(folds, 1)]
        cases += [(task + '_primary', train, valid, False, {}),
                  (task + '_full_refit', np.arange(len(X)), None, True, {})]
        for name, ti, vi, full, split_meta in cases:
            case = out / name; case.mkdir()
            tr = X.iloc[ti].copy(); va = None if full else X.iloc[vi].copy()
            if task == 'classification':
                if not full: tr = tr.reset_index(drop=True); va = va.reset_index(drop=True)
                query = X.iloc[:1].copy()
            else: query = X.iloc[np.linspace(0, len(X) - 1, 512, dtype=int)].copy() if full else va.copy()
            data = {'X_train': tr, 'y_train': y[ti], 'X_valid': va,
                    'y_valid': None if full else y[vi], 'X_test': query}
            with (case / 'input.pkl').open('xb') as f: pickle.dump(data, f, protocol=pickle.HIGHEST_PROTOCOL)
            fixtures.append({'name': name, 'task': task, 'metric': 'rmse' if task == 'regression' else 'macro_f1',
                'n_classes': count, 'refit': full, 'input': pin(case / 'input.pkl'),
                'training_rows': len(ti), 'validation_rows': 0 if vi is None else len(vi),
                'train_index_sha256': hashlib.sha256(np.asarray(ti, dtype='<i8').tobytes()).hexdigest(),
                'valid_index_sha256': None if vi is None else hashlib.sha256(np.asarray(vi, dtype='<i8').tobytes()).hexdigest(),
                **split_meta})
        del frame, X, y, data
    return fixtures, sources, folds


def run(args):
    archive, live_path, out = Path(args.archive).resolve(), Path(args.live_contract).resolve(), Path(args.output).resolve()
    helper_path = Path(__file__).with_name('probe_citation_scope.py')
    spec = importlib.util.spec_from_file_location('_bounded_rev17_plan', helper_path)
    bounded = importlib.util.module_from_spec(spec); spec.loader.exec_module(bounded)
    call_plan = bounded.verify_plan(args.bounded_call_plan, 600)
    assert checked(call_plan['execution_helper']) == Path(__file__).resolve()
    assert checked(call_plan['candidate_archive']) == archive
    assert call_plan['candidate_archive']['sha256'] == args.archive_sha256
    assert Path(call_plan['outputs']['training']).resolve() == out
    assert Path(call_plan['outputs']['proposals']).resolve() / 'summary.json' == live_path
    absolute_deadline = datetime.datetime.fromisoformat(call_plan['fixed_deadline_utc']).timestamp()
    assert sha(archive) == args.archive_sha256 and sha(PARENT) == PARENT_SHA
    inventory = source_inventory(archive); previous = source_inventory(PARENT, count=58)
    assert set(previous) == set(inventory)
    assert [k for k in sorted(previous) if inventory[k] != previous[k]] == ['frankenml_llm.py']
    live = read(live_path)
    assert live.get('both_trainable') is True and live['status'] == 'PASS' and live['candidate_sha256'] == args.archive_sha256 and live['source_sha256'] == inventory
    assert checked(live['bounded_call_plan']) == Path(args.bounded_call_plan).resolve()
    assert live.get('external_data_read') is False and live.get('fits') == 0
    receipts = [read(checked(x)) for x in live['records']]
    assert len(receipts) == 2 and {r['case'] for r in receipts} == set(CASE_IDS.values())
    independent_path = Path(args.independent_live_review).resolve()
    independent = read(independent_path)
    assert independent['schema'] == 'v41_rev18_independent_live_review_v1'
    assert independent['status'] == 'PASS' and independent['candidate_sha256'] == args.archive_sha256
    assert checked(independent['live_contract']) == live_path
    reviewed_cases = independent['cases']
    assert len(reviewed_cases) == 2 and {r['case'] for r in reviewed_cases} == set(CASE_IDS.values())
    for row in reviewed_cases:
        assert all(row.get(k) is True for k in ('current_strict_admission_passed', 'complete_pending_restored',
            'no_pending_duplicates', 'no_measured_duplicates'))
    assert independent.get('evidence_files')
    for record in independent['evidence_files']: checked(record)
    out.mkdir(parents=True, exist_ok=False)
    for row in receipts:
        assert row['passed'] is True and row.get('citations_bound') is True
        assert row.get('actual_live_calls') == 1 and row.get('production_request_outcome') == 'ok'
        assert row.get('raw_rejections') == 0 and row.get('no_pending_duplicates') and row.get('no_measured_duplicates')
    if any(not r.get('accepted') for r in receipts):
        write(out / 'summary.json', {'schema': 'v41_rev18_atomic_execution_validation_v1',
            'status': 'NOT_RUN_TOOL_DECISION', 'candidate_sha256': args.archive_sha256,
            'live_contract': pin(live_path), 'decision_kinds': {r['case']: 'candidate' if r.get('accepted') else 'research_action' for r in receipts},
            'api_calls': 0, 'physical_base_fits': 0, 'external_data_read': False,
            'reason': 'Fresh Planner selected a tool rather than a trainable candidate; no substitute model forced.'})
        return 2
    assert all(len(r['accepted']) == 1 and not r.get('actions') for r in receipts)
    candidates = {task: copy.deepcopy(next(r for r in receipts if r['case'] == case)['accepted'][0]) for task, case in CASE_IDS.items()}
    retirement = prior_retirement()
    os.sched_setaffinity(0, {15}); os.nice(max(0, 19 - os.getpriority(os.PRIO_PROCESS, 0)))
    actor = identity(os.getpid()); assert actor['namespace'] == call_plan['host']['namespace'] and actor['boot_id'] == call_plan['host']['boot_id']
    assert Path('/proc/1/comm').read_text().strip() == 'systemd'
    write(out / 'actor_started.json', {'identity': actor, 'bounded_call_plan': pin(args.bounded_call_plan), 'api_calls': 0, 'external_data_read': False})
    for key in list(os.environ):
        if any(word in key.upper() for word in ('API_KEY', 'AUTHORIZATION', 'CREDENTIAL', 'TOKEN')): os.environ.pop(key, None)
    os.environ.update(OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1', NUMEXPR_NUM_THREADS='1', PYTHONDONTWRITEBYTECODE='1')
    source = out / 'exact_zip'; source.mkdir()
    with zipfile.ZipFile(archive) as z: z.extractall(source)
    sys.path.insert(0, str(source))
    import numpy as np
    import psutil
    from frankenml_candidates import effective_config
    from frankenml_models import predict_bundle
    from frankenml_metrics import score_predictions, utility
    from frankenml_search import sanitize
    from frankenml_submission_state import fit_capacity_incomplete
    from frankenml_stacking import _check_fit
    from frankenml_threads import safe_threadpool_limits
    for task, candidate in candidates.items():
        assert candidate.get('origin') == 'llm' and candidate.get('evidence_audit', {}).get('passed') is True
        effective_config(candidate, task_type=task, metric='rmse' if task == 'regression' else 'macro_f1')
        write(out / (task + '_accepted_candidate.json'), candidate)
    start = time.monotonic()
    fixtures, inputs, folds = prepare_inputs(out)
    for fixture in fixtures:
        if fixture['name'].endswith('_primary'):
            matched = call_plan['inspection_fixtures'][fixture['task']]
            assert all(fixture[key] == matched[key] for key in ('train_index_sha256','valid_index_sha256','training_rows','validation_rows'))
    plan = {'schema': 'v41_rev18_atomic_execution_plan_v1', 'candidate_archive': pin(archive),
        'candidate_sha256': args.archive_sha256, 'source_sha256': inventory, 'script': pin(__file__),
        'bounded_call_plan': pin(args.bounded_call_plan), 'fixed_deadline_utc': call_plan['fixed_deadline_utc'],
        'live_contract': pin(live_path), 'independent_live_review': pin(independent_path),
        'accepted_live_receipts': live['records'], 'actor': actor,
        'accepted_candidates': {task: pin(out / (task + '_accepted_candidate.json')) for task in candidates},
        'fixtures': fixtures, 'source_inputs': inputs, 'previous_run_retirement': retirement,
        'cpu_pool': [15], 'threads': 1, 'nice': 19, 'worker_address_space_mib': 8192,
        'sampled_aggregate_rss_limit_mib': 8192, 'worker_model_seconds': 150,
        'worker_hard_seconds': 180, 'suite_hard_seconds': 600,
        'refit_rule': 'Same Engine family-capacity mapping from fresh primary best_iteration, then production sanitize(refit=True). Nested ensemble fixed capacities remain unchanged.',
        'scope': 'All fit/validation/query rows are pinned TRAIN. Full refit includes internal confirmation rows as training only; no separate confirmation scoring or selection. Original test files and external holdout are not opened.',
        'api_calls': 0, 'external_data_read': False, 'new_model_selection_performed': False}
    write(out / 'plan.json', plan); plan_hash = sha(out / 'plan.json')
    rows, workers, failure = [], [], None
    try:
        for fixture in fixtures:
            name, task, full = fixture['name'], fixture['task'], fixture['refit']; case = out / name
            candidate = copy.deepcopy(candidates[task]); capacity = None
            if full:
                primary = next(x for x in rows if x['name'] == task + '_primary')
                measured = primary.get('best_iteration'); key = CAPACITY_KEYS.get(candidate['family'])
                if measured and int(measured) > 0:
                    candidate['params'].pop('best_iteration', None)
                    if key: candidate['params'][key] = int(measured); capacity = {'parameter': key, 'value': int(measured)}
                candidate = sanitize(candidate, refit=True)
            request = {'work_dir': str(case), 'package_root': str(source), 'candidate': candidate,
                'task_type': task, 'metric': fixture['metric'], 'n_classes': fixture['n_classes'],
                'seed': 20261028, 'threads': 1, 'max_seconds': 150., 'save_model': True,
                'toolkit_enabled': True, 'task_metadata': {'text_columns': []}}
            write(case / 'request.json', request)
            row = {**{k: fixture[k] for k in ('name', 'task', 'refit', 'training_rows', 'validation_rows')},
                'status': 'FAIL', 'fit_completed': False, 'full_refit_complete': False,
                'reload_prediction_equal': False, 'finite_predictions': False,
                'request': pin(case / 'request.json'), 'measured_refit_capacity': capacity}
            rows.append(row); tic = time.monotonic(); owned = []
            assert time.monotonic() - start < 600, 'Suite exhausted before next worker'
            assert time.time() + 180 < absolute_deadline, 'Insufficient existing repair time for worker'
            env = os.environ.copy(); env['PYTHONPATH'] = str(source); (case / 'tmp').mkdir()
            env.update(TMPDIR=str(case / 'tmp'), TMP=str(case / 'tmp'), TEMP=str(case / 'tmp'))
            with (case / 'stdout.log').open('x') as stdout, (case / 'stderr.log').open('x') as stderr:
                proc = subprocess.Popen([sys.executable, '-B', '-m', 'frankenml_worker', str(case / 'request.json')],
                    cwd=case, env=env, stdout=stdout, stderr=stderr, preexec_fn=worker_limits)
                first = identity(proc.pid); assert first; owned.append(first); workers.append(first)
                write(case / 'process_started.json', {'identity': first})
                try:
                    while proc.poll() is None:
                        try: children = psutil.Process(proc.pid).children(recursive=True)
                        except psutil.NoSuchProcess:
                            if proc.poll() is not None: break
                            raise
                        for child in children:
                            found = identity(child.pid)
                            if found and not any(x['pid'] == found['pid'] for x in owned): owned.append(found); workers.append(found)
                        rss = psutil.Process(os.getpid()).memory_info().rss
                        for item in owned:
                            if same(item):
                                try: rss += psutil.Process(item['pid']).memory_info().rss
                                except psutil.NoSuchProcess: pass
                        if rss > 8192 * 1024**2: raise RuntimeError('sampled_aggregate_memory_limit')
                        if time.monotonic() - tic > 180 or time.monotonic() - start > 600 or time.time() >= absolute_deadline: raise TimeoutError('bounded_validation_deadline')
                        time.sleep(.05)
                    code = proc.wait()
                finally:
                    remaining = retire(proc, owned, workers, psutil)
                    write(case / 'process_retired.json', {'identities': owned, 'remaining': remaining, 'returncode': proc.returncode})
                    assert not remaining
            row.update(returncode=code, wall_seconds=time.monotonic() - tic)
            assert code == 0, 'Worker failed; raw local stderr retained'
            result = read(case / 'result.json')
            if result.get('status') == 'rejected':
                row.update(status='ADMISSION_REJECTED', admission=result.get('admission'), training_started=False)
                write(case / 'check.json', row)
                raise ValueError('Fresh candidate rejected by unchanged execution preflight; no fit claimed')
            assert not fit_capacity_incomplete(result['metadata'])
            assert all(result['isolation'].get(k) for k in ('sandboxed', 'filesystem_isolated', 'network_isolated'))
            assert result['actual_training_rows'] == fixture['training_rows'] and result['actual_validation_rows'] == fixture['validation_rows']
            with (case / 'input.pkl').open('rb') as f: data = pickle.load(f)
            with (case / 'model.pkl').open('rb') as f: model = pickle.load(f)
            with np.load(case / 'predictions.npz', allow_pickle=False) as saved:
                prediction = saved['test_pred']
                with safe_threadpool_limits(limits=1): reloaded = predict_bundle(model, data['X_test'])
                assert np.array_equal(prediction, reloaded) and np.isfinite(prediction).all()
                if not full:
                    row['score'] = float(score_predictions(data['y_valid'], saved['valid_pred'], fixture['metric'], fixture['n_classes']))
                    row['utility'] = float(utility(row['score'], fixture['metric'])); row['metric'] = fixture['metric']
            if full:
                _check_fit({**result, 'model': model}, candidate, fixture['training_rows']); row['full_refit_complete'] = True
            row.update(status='PASS', fit_completed=True, reload_prediction_equal=True, finite_predictions=True,
                best_iteration=result['best_iteration'], fit_seconds=result['fit_seconds'],
                worker_elapsed_seconds=result['worker_elapsed_seconds'], history_support=result['metadata'].get('history_support'),
                training_cleaning=result['metadata'].get('training_cleaning'), actual_worker_isolation=result['isolation'],
                result=pin(case / 'result.json'), saved_model=pin(case / 'model.pkl'))
            write(case / 'check.json', row)
            if name.endswith('_primary'):
                # Truthful newly measured feedback for a later *separate* real Planner call.
                trial_id = 'bounded_' + name
                feedback = {'schema': 'v41_rev18_bounded_numeric_feedback_v1', 'trial_id': trial_id,
                    'status': 'ok', 'origin': 'llm', 'candidate': copy.deepcopy(candidates[task]),
                    'score': row['score'], 'utility': row['utility'], 'metric': row['metric'],
                    'best_iteration': row['best_iteration'], 'elapsed_seconds': row['wall_seconds'],
                    'worker_started': True, 'training_started': True, 'training_completed': True,
                    'execution': {'status': 'ok', 'returncode': code}, 'metadata': result['metadata'],
                    'candidate_archive': pin(archive), 'actual_worker_check': pin(case / 'check.json'),
                    'live_contract': pin(live_path), 'source_split': fixture,
                    'purpose': 'bounded_real_fit_validation', 'full_run_record_claimed': False,
                    'future_feedback_request_executed': False, 'api_calls': 0, 'external_data_read': False}
                write(out / (task + '_numeric_feedback.json'), feedback)
            print(json.dumps({k: row.get(k) for k in ('name', 'status', 'score', 'wall_seconds', 'best_iteration')}), flush=True)
            del data, model, prediction, reloaded
        assert sha(out / 'plan.json') == plan_hash and inventory == {p.name: sha(p) for p in source.glob('*.py')}
    except Exception as exc: failure = {'error_type': type(exc).__name__, 'reason': str(exc)}
    historical = {r['name']: r for r in read(REG / 'summary.json')['cases']}
    quality = {'selection_guard_modified': False, 'external_goal_assessed': False, 'full_agent_selection_assessed': False}
    if all(any(r['name'] == f'regression_temporal_{i:02d}' and r['status'] == 'PASS' for r in rows) for i in (1, 2)):
        pairs = [{'window': i, 'candidate_rmse': next(r['score'] for r in rows if r['name'] == f'regression_temporal_{i:02d}'),
                  'historical_anchor_rmse': historical[f'temporal_{i:02d}_anchor']['rmse']} for i in (1, 2)]
        quality.update(pairs=pairs, historical_anchor_source=pin(REG / 'summary.json'),
            all_window_nonworse_predicate=all(p['candidate_rmse'] <= p['historical_anchor_rmse'] + 1e-12 for p in pairs),
            note='Historical anchors use the same TRAIN windows and unchanged execution code. This diagnostic does not replace full agent admission; a worse window remains worse.')
    summary = {'schema': 'v41_rev18_atomic_execution_validation_v1',
        'status': 'PASS' if failure is None and len(rows) == 6 and all(r['status'] == 'PASS' for r in rows) else 'FAIL',
        'candidate_sha256': args.archive_sha256, 'source_sha256': inventory, 'actor': actor, 'workers': workers,
        'cases': rows, 'physical_worker_fits': sum(r['fit_completed'] for r in rows),
        'full_refit_workers': sum(r['full_refit_complete'] for r in rows),
        'temporal_windows': sum(r['name'].startswith('regression_temporal') and r['fit_completed'] for r in rows),
        'primary_cases': sum(r['name'].endswith('_primary') and r['fit_completed'] for r in rows),
        'failure': failure, 'wall_seconds': time.monotonic() - start, 'quality_diagnostics': quality,
        'feedback_scope': 'Numeric feedback artifacts are newly measured. A later successful live reply must be independently proven; this helper makes no API calls.',
        'api_calls': 0, 'external_data_read': False, 'new_model_selection_performed': False,
        'evidence_files': [pin(out / 'plan.json'), pin(live_path), pin(independent_path), *[pin(out / r['name'] / 'check.json') for r in rows if (out / r['name'] / 'check.json').exists()]]}
    write(out / 'summary.json', summary); print(json.dumps({'summary': pin(out / 'summary.json'), 'status': summary['status']}), flush=True)
    return 0 if summary['status'] == 'PASS' else 1


def finalize(args):
    out = Path(args.output).resolve(); summary = read(out / 'summary.json')
    identities = [summary['actor'], *summary['workers']]; remaining = [row for row in identities if same(row)]
    assert not remaining
    write(out / 'process_retired.json', {'schema': 'v41_rev18_atomic_validation_retirement_v1', 'status': 'PASS',
        'candidate_sha256': summary['candidate_sha256'], 'summary_sha256': sha(out / 'summary.json'),
        'source_summary': pin(out / 'summary.json'), 'identities': identities, 'remaining': [],
        'no_owned_validation_workers_remaining': True, 'original_task_processes_modified': False,
        'created_utc': datetime.datetime.now(datetime.timezone.utc).isoformat()})
    print(json.dumps(pin(out / 'process_retired.json')))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(); parser.add_argument('action', choices=['run', 'finalize'])
    parser.add_argument('--archive'); parser.add_argument('--archive-sha256'); parser.add_argument('--live-contract')
    parser.add_argument('--independent-live-review'); parser.add_argument('--bounded-call-plan'); parser.add_argument('--output', required=True); args = parser.parse_args()
    if args.action == 'run': raise SystemExit(run(args))
    finalize(args)
