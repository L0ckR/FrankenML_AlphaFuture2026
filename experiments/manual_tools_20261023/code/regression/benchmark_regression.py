#!/usr/bin/env python3
"""Bounded, predeclared training-only temporal regression pilot.

freeze reads only the supplied TRAIN CSV. run never opens evaluator labels for
the last period. summarize requires all nine terminal receipts. No API calls.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time
import zipfile

METHODS = ('cat_history', 'cat_history_imputed', 'tabm_history')
CAT = dict(iterations=1500, learning_rate=.055, depth=6, l2_leaf_reg=5.,
           border_count=128, loss_function='RMSE', allow_writing_files=False, verbose=False)
HISTORY = dict(time_column='Year_Factor', keys=[['floor_area', 'building_class',
               'State_Factor', 'facility_type', 'year_built']], smoothing=2.,
               include_target_trend=True, include_time_gap=True)
IMPUTE = [dict(column='energy_star_rating', zero_missing=False),
          dict(column='year_built', zero_missing=True)]

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def read(path):
    return json.loads(Path(path).read_text())

def write(path, value):
    with Path(path).open('x') as f:
        json.dump(value, f, ensure_ascii=False, indent=2, allow_nan=False)

def verify_runtime(inventory, expected_root):
    root = Path(expected_root).resolve()
    if Path(inventory['root']).resolve() != root:
        raise ValueError('Runtime inventory root mismatch')
    actual = {str(p.relative_to(root)): p for p in root.rglob('*')
              if p.is_file() and '__pycache__' not in p.parts and p.suffix not in {'.pyc','.pyo'}}
    if set(actual) != set(inventory['files']):
        raise ValueError('Runtime file membership mismatch')
    for rel, record in inventory['files'].items():
        if actual[rel].stat().st_size != record['size'] or sha(actual[rel]) != record['sha256']:
            raise ValueError('Runtime file content mismatch: ' + rel)

def load_frame(path, categories):
    import pandas as pd
    frame = pd.read_csv(path, dtype={column: 'object' for column in categories})
    for column in categories:
        frame[column] = frame[column].astype('object')
    return frame

def freeze(args):
    import numpy as np
    import pandas as pd
    out = Path(args.output).resolve()
    out.mkdir(parents=True, exist_ok=False)
    archive = Path(args.archive).resolve()
    if sha(archive) != args.archive_sha256:
        raise ValueError('Source archive SHA mismatch')
    source = out / 'source'; source.mkdir()
    with zipfile.ZipFile(archive) as z:
        if z.testzip() is not None:
            raise ValueError('Source CRC failed')
        for item in z.infolist():
            if '/' in item.filename or item.filename in ('.', '..'):
                raise ValueError('Flat source required')
            if item.filename.endswith('.py') or item.filename == 'requirements.txt':
                (source / item.filename).write_bytes(z.read(item))
    tabm = out / 'tabm'; tabm.mkdir()
    shutil.copy2(Path(args.tabm_dir) / 'tabm_adapter.py', tabm)
    shutil.copytree(Path(args.tabm_dir) / 'vendor', tabm / 'vendor')
    inventory_path = Path(args.tabm_runtime_inventory)
    verify_runtime(read(inventory_path), args.torch_runtime)
    shutil.copy2(inventory_path, out/'runtime_inventory.json')
    shutil.copy2(__file__, out / 'benchmark_regression.py')
    train_path = Path(args.train_csv).resolve()
    dictionary = pd.read_csv(args.dictionary)
    features = dictionary.loc[dictionary.role.eq('feature'), 'feature'].tolist()
    categories = dictionary.loc[dictionary.dtype.eq('category'), 'feature'].tolist()
    frame = load_frame(train_path, categories)
    required = features + ['site_eui', 'id']
    if set(frame) != set(required) or len(features) != len(set(features)):
        raise ValueError('Unexpected input schema')
    times = pd.to_numeric(frame[HISTORY['time_column']], errors='raise').to_numpy()
    periods = np.unique(times)
    if len(periods) != 4 or not np.isfinite(times).all():
        raise ValueError('Pilot requires exactly four ordered training periods')
    target = pd.to_numeric(frame.site_eui, errors='raise').to_numpy()
    if not np.isfinite(target).all() or not frame.id.is_unique:
        raise ValueError('Invalid training labels/row identities')
    data = out / 'data'; data.mkdir()
    evaluator = out / 'evaluator'; evaluator.mkdir()
    windows = []
    for wi, period in enumerate(periods[1:]):
        name = 'period_' + str(int(period))
        fit = np.flatnonzero(times < period); valid = np.flatnonzero(times == period)
        directory = data / name; directory.mkdir()
        frame.iloc[fit][features + ['site_eui']].to_csv(directory / 'train.csv', index=False)
        frame.iloc[valid][features].to_csv(directory / 'valid_features.csv', index=False)
        label_path = evaluator / (name + '.npy')
        np.save(label_path, target[valid])
        if wi < 2:
            np.save(directory / 'early_stop_labels.npy', target[valid])
        split_hash = hashlib.sha256(fit.astype('<i8').tobytes() + valid.astype('<i8').tobytes()).hexdigest()
        windows.append(dict(id=name, period=float(period), fit_rows=len(fit), valid_rows=len(valid),
                            split_hash=split_hash, role='development' if wi < 2 else 'locked_confirmation',
                            early_stopping_labels_available=wi < 2))
    files = {str(p.relative_to(out)): sha(p) for p in out.rglob('*') if p.is_file()}
    plan = dict(schema_version=1, scope='previously_exposed_training_only_temporal_diagnostics',
                claims=dict(independent_fresh_holdout=False, boosters_score=False, sota_reproduction=False),
                seed=args.seed, threads=args.threads, seconds=args.seconds, memory_mb=args.memory_mb,
                methods=list(METHODS), features=features, categories=categories, history=HISTORY,
                catboost=CAT, imputation=IMPUTE,
                imputer=dict(n_estimators=200, learning_rate=.05, num_leaves=15, max_depth=-1,
                             min_child_samples=30, reg_lambda=5., verbosity=-1),
                tabm_config=dict(k=16, d_block=128, n_blocks=3, dropout=.1,
                                 learning_rate=.002, weight_decay=.0003, batch_size=256,
                                 prediction_batch_size=512, max_epochs=1000, patience=12,
                                 numeric_transform='quantile'),
                fixed_final_rounds='ceil(mean(best completed rounds on BOTH development windows)); no confirmation early stopping',
                fixed_blend=dict(members=['cat_history', 'tabm_history'], weights=[.5, .5]),
                windows=windows, source_archive_sha256=args.archive_sha256,
                original_train_path=str(train_path), original_train_sha256=sha(train_path),
                dictionary_sha256=sha(args.dictionary), task_sha256=sha(args.task),
                runtime_python=os.path.abspath(args.python), torch_runtime=str(Path(args.torch_runtime).resolve()),
                runtime_inventory_sha256=sha(out/'runtime_inventory.json'),
                maximum_primary_fits=9, maximum_feature_imputer_fits=6,
                exclusion='No test.csv, official period5/6 labels, or current hourly predictions are loaded.', files=files)
    write(out / 'plan.json', plan)
    print(json.dumps(dict(plan=str(out / 'plan.json'), sha256=sha(out / 'plan.json'), windows=windows)))

def verify(out, plan):
    for rel, expected in plan['files'].items():
        if sha(out / rel) != expected:
            raise ValueError('Frozen file mismatch: ' + rel)
    if plan['runtime_inventory_sha256'] != sha(out/'runtime_inventory.json'):
        raise ValueError('Runtime inventory seal mismatch')
    verify_runtime(read(out/'runtime_inventory.json'), plan['torch_runtime'])

def learned_fill(a, b, plan, deadline):
    """X-only feature reconstruction; original columns and missingness retained."""
    import numpy as np
    import pandas as pd
    from lightgbm import LGBMRegressor
    result_a, result_b = a.copy(), b.copy()
    evidence = []
    for spec in plan['imputation']:
        if time.monotonic() >= deadline:
            raise TimeoutError('Feature-imputation deadline')
        column = spec['column']
        va = pd.to_numeric(a[column], errors='coerce').to_numpy(float)
        vb = pd.to_numeric(b[column], errors='coerce').to_numpy(float)
        ma = ~np.isfinite(va); mb = ~np.isfinite(vb)
        if spec['zero_missing']:
            ma |= va == 0; mb |= vb == 0
        # No supervised history or target-derived columns can enter this fit.
        used = [c for c in plan['features'] if c != column]
        x, v = a[used].copy(), b[used].copy()
        for c in used:
            if c in plan['categories']:
                cats = pd.Index(x[c].dropna().astype(str).unique())
                x[c] = pd.Categorical(x[c].astype('string'), categories=cats)
                v[c] = pd.Categorical(v[c].astype('string'), categories=cats)
        name = '__learned_fill_' + column
        if name in a or name + '_missing' in a:
            raise ValueError('Derived feature collision')
        if int((~ma).sum()) < 100 or np.unique(va[~ma]).size < 3:
            evidence.append(dict(column=column, fitted=False, reason='insufficient_observed_feature_values'))
            continue
        model = LGBMRegressor(**plan['imputer'], n_jobs=plan['threads'],
                             random_state=plan['seed'], deterministic=True, force_col_wise=True)
        t = time.monotonic()
        model.fit(x.loc[~ma], va[~ma])
        if time.monotonic() >= deadline:
            raise TimeoutError('Feature-imputation deadline')
        fa, fb = va.copy(), vb.copy()
        if ma.any(): fa[ma] = model.predict(x.loc[ma])
        if mb.any(): fb[mb] = model.predict(v.loc[mb])
        result_a[name] = fa; result_b[name] = fb
        result_a[name + '_missing'] = ma.astype('int8'); result_b[name + '_missing'] = mb.astype('int8')
        evidence.append(dict(column=column, fitted=True, fit_rows=int((~ma).sum()),
                             filled_train=int(ma.sum()), filled_valid=int(mb.sum()),
                             seconds=time.monotonic()-t, training_target='input_feature_not_site_eui',
                             source_columns=used))
    return result_a, result_b, evidence

def worker(args):
    import numpy as np
    out = Path(args.output).resolve(); plan = read(out / 'plan.json')
    # Inputs are verified by the supervisor; the worker does not open evaluator files.
    sys.path[:0] = [str(out / 'source'), str(out / 'tabm')]
    from frankenml_supervised_features import TemporalHistoryEncoder
    from frankenml_features import FeatureBuilder
    window = next(w for w in plan['windows'] if w['id'] == args.window)
    job = out / 'runs' / args.window / args.method
    started = time.monotonic(); deadline = started + plan['seconds'] - 3.
    data = out / 'data' / args.window
    a = load_frame(data / 'train.csv', plan['categories'])
    y = a.pop('site_eui').to_numpy(float)
    b = load_frame(data / 'valid_features.csv', plan['categories'])
    final = window['role'] == 'locked_confirmation'
    yv = None if final else np.load(data / 'early_stop_labels.npy', allow_pickle=False)
    rounds = None
    if final:
        chosen = []
        for prior in plan['windows'][:2]:
            result = read(out / 'runs' / prior['id'] / args.method / 'result.json')
            if result.get('status') != 'ok' or result.get('best_rounds', 0) < 1:
                raise ValueError('Cannot lock final rounds after incomplete development')
            chosen.append(result['best_rounds'])
        rounds = int(math.ceil(sum(chosen) / len(chosen)))
    history = TemporalHistoryEncoder(plan['history'])
    aa = history.fit_transform(a, y); bb = history.transform(b)
    offa = history.prediction_baseline(aa, 'last_mean')
    offb = history.prediction_baseline(bb, 'last_mean')
    cold = bb['__history_0_cold_start'].to_numpy(bool)
    imp = []
    if args.method == 'cat_history_imputed':
        # The imputer receives raw X only, never supervised history columns.
        ia, ib, imp = learned_fill(a, b, plan, deadline)
        for c in ia:
            if c not in a:
                aa[c] = ia[c].to_numpy(); bb[c] = ib[c].to_numpy()
    model_seconds = time.monotonic()
    if args.method.startswith('cat_'):
        from catboost import CatBoostRegressor
        builder = FeatureBuilder({}, family='catboost')
        ta, tb = builder.fit_transform(aa), builder.transform(bb)
        params = dict(plan['catboost'], random_seed=plan['seed'], thread_count=plan['threads'])
        if rounds is not None: params['iterations'] = rounds
        class Stop:
            def after_iteration(self, info): return time.monotonic() < deadline - 10.
        model = CatBoostRegressor(**params)
        kw = dict(callbacks=[Stop()])
        if not final: kw.update(eval_set=(tb, yv-offb), early_stopping_rounds=100, use_best_model=True)
        model.fit(ta, y-offa, cat_features=builder.categorical_indices_, **kw)
        best = int(model.tree_count_)
        if final and best != rounds:
            raise TimeoutError('Fixed final CatBoost fit did not complete all locked rounds')
        pred = model.predict(tb) + offb
        model_meta = dict(parameters=params, best_iteration_count=best)
    else:
        from tabm_adapter import TabMAdapter
        model = TabMAdapter('regression', 'rmse', seconds=max(1., deadline-time.monotonic()),
                            threads=plan['threads'], seed=plan['seed'], config=plan['tabm_config'])
        if final: model.fit_fixed(aa, y-offa, epochs=rounds, deadline=deadline)
        else: model.fit(aa, y-offa, bb, yv-offb, deadline=deadline)
        pred = model.predict(bb, deadline=deadline) + offb
        best = int(model.best_epoch_)
        model_meta = model.metadata_
    pred = np.asarray(pred, dtype=float).reshape(-1)
    if len(pred) != len(b) or not np.isfinite(pred).all() or time.monotonic() >= deadline:
        raise ValueError('Invalid or late completed prediction')
    np.save(job / 'prediction.npy', pred)
    np.save(job / 'history_baseline.npy', offb)
    np.save(job / 'cold.npy', cold)
    write(job / 'result.json', dict(status='ok', method=args.method, window=args.window,
          final_fixed_refit=final, confirmation_labels_consumed_by_fit=False,
          best_rounds=best, locked_rounds=rounds, history=history.metadata(), imputation=imp,
          model=model_meta, physical_target_model_fits=1, physical_feature_model_fits=sum(x['fitted'] for x in imp),
          model_seconds=time.monotonic()-model_seconds, seconds=time.monotonic()-started,
          prediction_sha256=sha(job/'prediction.npy'), split_hash=window['split_hash']))

def rss_tree(pid):
    """Best-effort aggregate resident set sampling, not a hard OS allocation cap."""
    entries = {}
    for path in Path('/proc').glob('[0-9]*/status'):
        try:
            fields = dict(line.split(':', 1) for line in path.read_text().splitlines() if ':' in line)
            entries[int(path.parent.name)] = (int(fields['PPid']), int(fields.get('VmRSS', '0 kB').split()[0])*1024)
        except (OSError, KeyError, ValueError): pass
    owned = {pid}
    while True:
        more = {p for p, (parent, _) in entries.items() if parent in owned}
        if more <= owned: break
        owned |= more
    return sum(entries[p][1] for p in owned if p in entries)

def run(args):
    out = Path(args.output).resolve(); plan = read(out / 'plan.json'); verify(out, plan)
    write(out/'run_started.json', dict(plan_sha256=sha(out/'plan.json'), started_unix=time.time()))
    all_started = time.monotonic()
    for window in plan['windows']:
        for method in plan['methods']:
            job = out/'runs'/window['id']/method; job.mkdir(parents=True, exist_ok=False)
            command = [plan['runtime_python'], str(out/'benchmark_regression.py'), '_worker',
                       '--output', str(out), '--window', window['id'], '--method', method]
            env = dict(os.environ)
            env.update(PYTHONPATH=plan['torch_runtime'], PYTHONDONTWRITEBYTECODE='1',
                       PYTHONPYCACHEPREFIX=str(job/'empty_pycache'), CUDA_VISIBLE_DEVICES='',
                       OMP_NUM_THREADS=str(plan['threads']), OPENBLAS_NUM_THREADS=str(plan['threads']),
                       MKL_NUM_THREADS=str(plan['threads']), NUMEXPR_NUM_THREADS=str(plan['threads']))
            started = time.monotonic(); reason = None; peak = 0
            with (job/'worker.log').open('xb') as log:
                process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT,
                                           env=env, start_new_session=True)
                try:
                    while process.poll() is None:
                        peak = max(peak, rss_tree(process.pid))
                        if time.monotonic()-started > plan['seconds']: reason = 'wall_deadline'
                        if peak > plan['memory_mb']*1024*1024: reason = 'aggregate_rss_limit'
                        if reason:
                            os.killpg(process.pid, signal.SIGKILL); break
                        time.sleep(.25)
                    returncode = process.wait(timeout=10)
                finally:
                    if process.poll() is None:
                        os.killpg(process.pid, signal.SIGKILL); process.wait()
            result = None
            try: result = read(job/'result.json')
            except (OSError, ValueError): pass
            ok = reason is None and returncode == 0 and isinstance(result, dict) and result.get('status') == 'ok'
            if ok:
                ok = result.get('prediction_sha256') == sha(job/'prediction.npy')
            write(job/'receipt.json', dict(status='ok' if ok else 'failed', returncode=returncode,
                  stop_reason=reason, elapsed_seconds=time.monotonic()-started, peak_sampled_tree_rss_bytes=peak,
                  command=command, plan_sha256=sha(out/'plan.json'), log_sha256=sha(job/'worker.log')))
            print(json.dumps(dict(window=window['id'], method=method, status='ok' if ok else 'failed')), flush=True)
    write(out/'run_completed.json', dict(terminal_attempts=9, seconds=time.monotonic()-all_started))

def summarize(args):
    import numpy as np
    out = Path(args.output).resolve(); plan = read(out/'plan.json'); verify(out, plan)
    if not (out/'run_completed.json').exists(): raise ValueError('Nine-attempt completion barrier is closed')
    for w in plan['windows']:
        for m in plan['methods']:
            receipt = read(out/'runs'/w['id']/m/'receipt.json')
            if receipt['plan_sha256'] != sha(out/'plan.json'): raise ValueError('Receipt provenance mismatch')
    write(out/'evaluation_started.json', dict(plan_sha256=sha(out/'plan.json'), one_shot=True))
    rows = []
    for w in plan['windows']:
        y = np.load(out/'evaluator'/(w['id']+'.npy'), allow_pickle=False)
        predictions = {}
        for m in plan['methods']:
            job = out/'runs'/w['id']/m; receipt = read(job/'receipt.json')
            row = dict(window=w['id'], role=w['role'], method=m, status=receipt['status'], seconds=receipt['elapsed_seconds'])
            if row['status'] == 'ok':
                result = read(job/'result.json')
                if result['prediction_sha256'] != sha(job/'prediction.npy'): raise ValueError('Prediction hash mismatch')
                p = np.load(job/'prediction.npy', allow_pickle=False); predictions[m] = p
                cold = np.load(job/'cold.npy', allow_pickle=False)
                row.update(rmse=float(np.sqrt(np.mean((y-p)**2))), best_rounds=result['best_rounds'],
                           model_fits=1, feature_fits=result['physical_feature_model_fits'],
                           slices={name:dict(n=int(mask.sum()), rmse=float(np.sqrt(np.mean((y[mask]-p[mask])**2))))
                                   for name, mask in [('cold', cold), ('warm', ~cold)] if mask.any()})
            rows.append(row)
        if all(m in predictions for m in ['cat_history','tabm_history']):
            p = .5*(predictions['cat_history']+predictions['tabm_history'])
            rows.append(dict(window=w['id'], role=w['role'], method='fixed_half_cat_tabm',
                             status='ok', rmse=float(np.sqrt(np.mean((y-p)**2))), additional_fits=0))
    write(out/'summary.json', dict(scope=plan['scope'], results=rows,
          limitation='Historical development labels; no new outer metric or Kaggle/SOTA claim. Same budget cap, actual work may differ.'))
    print(json.dumps(rows, indent=2))

def main():
    parser = argparse.ArgumentParser(); sub = parser.add_subparsers(dest='action', required=True)
    p = sub.add_parser('freeze')
    for key in ['output','archive','archive-sha256','train-csv','dictionary','task','tabm-dir','python','torch-runtime','tabm-runtime-inventory']:
        p.add_argument('--'+key, required=True)
    p.add_argument('--seconds', type=int, default=600); p.add_argument('--threads', type=int, default=8)
    p.add_argument('--memory-mb', type=int, default=24576); p.add_argument('--seed', type=int, default=20261028)
    for name in ['run','summarize','_worker']:
        p = sub.add_parser(name); p.add_argument('--output', required=True)
        if name == '_worker':
            p.add_argument('--window', required=True); p.add_argument('--method', choices=METHODS, required=True)
    args = parser.parse_args()
    {'freeze':freeze,'run':run,'summarize':summarize,'_worker':worker}[args.action](args)

if __name__ == '__main__': main()
