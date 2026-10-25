#!/usr/bin/env python3
"""Fixed training-only classification research. No official test or API access.

Prepare -> four terminal method receipts -> frozen dev selection -> one-time
confirmation. The public training data were used historically: this is a local
development comparison, not a new external holdout or platform score.
"""
from __future__ import annotations
import argparse
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

METHODS = ('lgb_reference', 'lgb_groupbalanced', 'catboost_ordered', 'tabm')
SEED = 20261029
LGB = dict(n_estimators=3000, learning_rate=.04, num_leaves=63,
    min_child_samples=35, reg_lambda=5., reg_alpha=.05, colsample_bytree=.9,
    subsample=.85, subsample_freq=1, max_bin=255)
CAT = dict(iterations=3000, depth=7, learning_rate=.05, l2_leaf_reg=5.,
    border_count=128, boosting_type='Ordered')


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda: f.read(1024 * 1024), b''): h.update(b)
    return h.hexdigest()


def read(path): return json.loads(Path(path).read_text())


def save(path, value):
    with Path(path).open('x') as f:
        json.dump(value, f, indent=2, ensure_ascii=False, allow_nan=False); f.write('\n')


def require(condition, message):
    if not condition: raise ValueError(message)


def verify_runtime(inventory_path):
    inventory = read(inventory_path); root = Path(inventory['root']).resolve()
    require(root.is_dir(), 'Missing isolated runtime')
    actual = {}
    for path in root.rglob('*'):
        require(not path.is_symlink(), 'Runtime symlink is not sealed')
        if path.is_file() and '__pycache__' not in path.parts and path.suffix not in ('.pyc', '.pyo'):
            actual[str(path.relative_to(root))] = path
    require(set(actual) == set(inventory['files']), 'Runtime file inventory changed')
    for name, path in actual.items():
        item = inventory['files'][name]
        require(path.stat().st_size == item['size'] and sha(path) == item['sha256'], 'Runtime bytes changed: '+name)
    return str(root)


def lgb_deadline_callback(early_stopping, deadline, clock=time.monotonic):
    # Execute after LightGBM's order-30 callback has updated its real checkpoint.
    # One explicit validation metric is configured, so index zero is authoritative.
    def stop(env):
        if clock() >= deadline:
            from lightgbm.callback import EarlyStopException
            require(early_stopping.enabled and early_stopping.best_iter and early_stopping.best_score_list,
                    'Deadline without an evaluated checkpoint')
            raise EarlyStopException(early_stopping.best_iter[0], early_stopping.best_score_list[0])
    stop.order = 40
    return stop


def partitions(X, y, seed=SEED):
    import numpy as np
    import pandas as pd
    from sklearn.model_selection import StratifiedGroupKFold
    groups = pd.util.hash_pandas_object(X, index=False).to_numpy()
    development, confirmation = next(StratifiedGroupKFold(5, shuffle=True,
        random_state=seed).split(X, y, groups))
    folds = list(StratifiedGroupKFold(8, shuffle=True, random_state=seed+1)
        .split(X.iloc[development], y[development], groups[development]))
    stop, calibration, dev = [development[folds[i][1]] for i in range(3)]
    fit = np.setdiff1d(development, np.concatenate([stop, calibration, dev]))
    out = dict(fit=fit, stop=stop, calibration=calibration, dev=dev, confirmation=confirmation)
    n_classes = len(np.unique(y))
    require(len(np.unique(np.concatenate(list(out.values())))) == len(y), 'Incomplete partitions')
    for name, idx in out.items():
        require(len(np.unique(y[idx])) == n_classes, 'Class absent from '+name)
        for other, ix in out.items():
            if name != other:
                require(not np.intersect1d(groups[idx], groups[ix]).size, 'Duplicate group crosses partitions')
    return out, groups


def prepare(args):
    import importlib.metadata as md
    import numpy as np
    import pandas as pd
    adapter = args.tabm_adapter.resolve()
    require(adapter.is_file(), 'A frozen TabM adapter is required before preparation')
    dependencies = [adapter, *[p.resolve() for p in args.tabm_files]]
    require(len(set(dependencies)) == len(dependencies), 'Duplicate adapter dependency')
    for path in dependencies: require(path.is_file(), 'Missing declared dependency '+str(path))
    runtime_inventory = args.tabm_runtime_inventory.resolve()
    runtime_root = verify_runtime(runtime_inventory)
    output = args.output.resolve(); output.mkdir(parents=True, exist_ok=False)
    frame = pd.read_csv(args.source)
    require(args.target in frame and args.id_column in frame, 'Missing declared target/ID')
    require(frame[args.id_column].is_unique and frame[args.target].notna().all(), 'Invalid IDs/target')
    ids = frame.pop(args.id_column).astype(str).to_numpy(); target = frame.pop(args.target)
    classes = sorted(target.astype(str).unique()); y = pd.Categorical(target.astype(str), categories=classes).codes
    require(len(classes) >= 2, 'Multiclass target required')
    idx, groups = partitions(frame, y, args.seed)
    inputs = output/'inputs'; inputs.mkdir(); private = output/'observer_private'; private.mkdir(mode=0o700)
    # Worker obtains fit/early-stop labels only; prediction frame carries no y.
    for part in ('fit', 'stop'):
        frame.iloc[idx[part]].to_pickle(inputs/(part+'_X.pkl'))
        np.save(inputs/(part+'_y.npy'), y[idx[part]])
    prediction_parts = ('calibration', 'dev', 'confirmation')
    query_idx = np.concatenate([idx[k] for k in prediction_parts])
    frame.iloc[query_idx].to_pickle(inputs/'prediction_X.pkl')
    np.savez_compressed(private/'labels.npz', **{k: y[idx[k]] for k in prediction_parts})
    np.savez_compressed(private/'split.npz', **idx, groups=groups, ids=ids)
    offsets = {}; cursor = 0
    for part in prediction_parts:
        offsets[part] = [cursor, cursor + len(idx[part])]; cursor += len(idx[part])
    protocol = {'schema_version': 1, 'created_unix': time.time(), 'seed': args.seed,
        'source': {'path': str(args.source.resolve()), 'sha256': sha(args.source)},
        'script': {'path': str(Path(__file__).resolve()), 'sha256': sha(__file__)},
        'target': args.target, 'id_column': args.id_column, 'features': list(frame.columns),
        'classes': classes, 'methods': list(METHODS), 'seconds_per_method': 1800,
        'threads': 8, 'memory_mb': 24576, 'lgb_params': LGB, 'cat_params': CAT,
        'class_weight_power': .5, 'group_weight_power': .5,
        'tabm_adapter': str(adapter), 'tabm_dependencies': {str(p): sha(p) for p in dependencies},
        'tabm_runtime': {'root':runtime_root,'inventory_path':str(runtime_inventory),
            'inventory_sha256':sha(runtime_inventory),'scope':'isolated non-bytecode tree; fresh per-worker pycache prefix'},
        'partitions': {k: {'rows': len(v), 'groups': len(np.unique(groups[v])),
            'class_counts': np.bincount(y[v], minlength=len(classes)).tolist(),
            'indices_sha256': hashlib.sha256(np.asarray(v, dtype='<i8').tobytes()).hexdigest()}
            for k, v in idx.items()}, 'prediction_offsets': offsets,
        'files': {str(p.relative_to(output)): sha(p) for d in (inputs, private) for p in sorted(d.iterdir())},
        'base_versions': {name: md.version(name) for name in ('numpy','pandas','scipy','scikit-learn','lightgbm','catboost','psutil')},
        'selection_rule': 'maximum dev MacroF1; ties retain earlier method in fixed order; failed methods remain failed',
        'calibration': 'one scalar temperature fitted to calibration NLL only, bounded [0.25,4]; argmax unchanged',
        'confirmation_policy': 'all four terminal receipts and immutable dev selection before one-time scoring',
        'group_definition': 'exact equality of all supplied non-ID non-target predictors (pandas 64-bit hash)',
        'limitations': ['Input train was previously used in project development; no fresh external-independence claim.',
            'No IP/session/timestamps supplied: duplicate grouping does not establish independent traffic sessions.',
            'Rare-class confirmation support is small; per-class counts must accompany MacroF1.',
            'Random grouped development does not reproduce the official cross-capture train/test shift.',
            'No official test rows/labels or public dataset labels are loaded by this benchmark.',
            'Calibration does not change hard predictions; probability metrics and MacroF1 are distinct.',
            'Fixed models are compared under equal ceilings, not equal used time or exhaustive tuning.',
            'Prepared pickle files are trusted local artifacts bound by SHA, never untrusted uploads.',
            'The 1800-second worker ceiling includes imports/preprocessing/training/prediction; observer calibration/reporting is separately timed overhead.',
            'No full refit is performed: all methods predict from the same fit plus early-stop protocol.']}
    save(output/'protocol.json', protocol)
    print(json.dumps({'prepared': str(output/'protocol.json'), 'partitions': protocol['partitions'],
                      'models_trained': 0, 'official_test_read': False}))


def verify(protocol, private=False):
    protocol = Path(protocol).resolve(); plan = read(protocol); root = protocol.parent
    require(sha(plan['script']['path']) == plan['script']['sha256'], 'Benchmark source changed')
    require(sha(plan['tabm_runtime']['inventory_path']) == plan['tabm_runtime']['inventory_sha256'], 'Runtime inventory changed')
    for name, digest in plan['tabm_dependencies'].items(): require(sha(name) == digest, 'TabM dependency changed')
    for name, digest in plan['files'].items():
        if private or not name.startswith('observer_private/'):
            require(sha(root/name) == digest, 'Prepared data changed: '+name)
    return plan, root


def probabilities(values, rows, classes):
    import numpy as np
    p = np.asarray(values, dtype=float)
    require(p.shape == (rows, classes) and np.isfinite(p).all() and (p >= 0).all(), 'Invalid probabilities')
    require(np.all(p.sum(axis=1) > 0), 'Zero probability mass')
    return p / p.sum(axis=1, keepdims=True)


def metrics(y, p, names):
    import numpy as np
    from sklearn.metrics import confusion_matrix, precision_recall_fscore_support, accuracy_score, f1_score, log_loss
    hard = p.argmax(axis=1); labels = np.arange(len(names))
    precision, recall, f1, support = precision_recall_fscore_support(y, hard, labels=labels, zero_division=0)
    confidence = p.max(axis=1); correct = hard == y; ece = 0.; bins = []
    for lower in np.arange(15) / 15:
        mask = (confidence >= lower) & (confidence < lower+1/15 if lower < 14/15 else confidence <= 1)
        if mask.any():
            acc, conf = float(correct[mask].mean()), float(confidence[mask].mean())
            ece += float(mask.mean()) * abs(acc-conf)
            bins.append({'count': int(mask.sum()), 'mean_confidence': conf, 'accuracy': acc})
    return {'macro_f1': float(f1.mean()), 'weighted_f1': float(f1_score(y, hard, average='weighted')),
        'accuracy': float(accuracy_score(y, hard)), 'log_loss': float(log_loss(y, p, labels=labels)),
        'multiclass_brier': float(np.mean(np.sum((p-np.eye(len(names))[y])**2, axis=1))),
        'ece_15_equal_width': ece, 'reliability_bins': bins, 'confusion': confusion_matrix(y, hard, labels=labels).tolist(),
        'per_class': {name: {'support': int(support[i]), 'precision': float(precision[i]),
            'recall': float(recall[i]), 'f1': float(f1[i])} for i, name in enumerate(names)}}


def temperature(p, value):
    import numpy as np
    z = np.log(np.clip(p, 1e-15, 1)) / value; z -= z.max(axis=1, keepdims=True)
    z = np.exp(z); return z / z.sum(axis=1, keepdims=True)


def fit_temperature(y, p):
    import numpy as np
    from scipy.optimize import minimize_scalar
    def loss(log_t): return float(-np.log(np.clip(temperature(p, np.exp(log_t))[np.arange(len(y)), y], 1e-15, 1)).mean())
    result = minimize_scalar(loss, bounds=(math.log(.25), math.log(4)), method='bounded', options={'maxiter': 60})
    return float(np.exp(result.x)) if result.success and loss(result.x) < loss(0.) else 1.


def weights(X, y, classes, groupbalanced):
    import numpy as np
    import pandas as pd
    count = np.bincount(y, minlength=classes); require((count > 0).all(), 'Training class absent')
    class_weight = (len(y)/(classes*count))**.5
    w = np.ones(len(y))
    if groupbalanced:
        groups = pd.util.hash_pandas_object(X, index=False)
        w = groups.map(groups.value_counts()).to_numpy(dtype=float)**(-.5)
        # Keep each class's total influence equal to the baseline; only the
        # distribution of weight across duplicate groups within class changes.
        means = np.bincount(y, weights=w, minlength=classes)/count
        w /= means[y]
    w *= class_weight[y]; w /= w.mean()
    return w


def tree_frames(train, valid, query, family):
    import numpy as np
    import pandas as pd
    frames = [v.copy() for v in (train, valid, query)]; categorical = []
    for name in train.columns:
        if pd.api.types.is_numeric_dtype(train[name]):
            median = float(train[name].median()) if train[name].notna().any() else 0.
            for frame in frames: frame[name] = frame[name].replace([np.inf, -np.inf], np.nan).fillna(median)
        else:
            categorical.append(name)
            if family == 'lightgbm':
                levels = sorted(train[name].astype(object).astype('string').dropna().unique())
                for frame in frames: frame[name] = pd.Categorical(frame[name].astype(object).astype('string'), categories=levels)
            else:
                for frame in frames: frame[name] = frame[name].astype(object).astype('string').fillna('__MISSING__').astype(str)
    return *frames, categorical


def worker(args):
    plan, root = verify(args.protocol); started = time.monotonic()
    deadline = float(os.environ['MANUAL_DEADLINE_MONOTONIC']); require(started < deadline, 'Deadline before imports')
    import numpy as np
    import pandas as pd
    inp = root/'inputs'; train = pd.read_pickle(inp/'fit_X.pkl'); valid = pd.read_pickle(inp/'stop_X.pkl')
    query = pd.read_pickle(inp/'prediction_X.pkl'); y = np.load(inp/'fit_y.npy'); yv = np.load(inp/'stop_y.npy')
    count = len(plan['classes']); w = weights(train, y, count, args.method == 'lgb_groupbalanced')
    fit_end = deadline - min(60., max(10., (deadline-started)*.1))
    metadata = {}; method = args.method
    if method.startswith('lgb_'):
        import lightgbm as lgb
        a,b,c,cat = tree_frames(train, valid, query, 'lightgbm')
        estimator = lgb.LGBMClassifier(**plan['lgb_params'], n_jobs=plan['threads'], random_state=plan['seed'],
            objective='multiclass', metric='None', verbosity=-1, deterministic=True, force_col_wise=True)
        def macro(target, pred):
            hard = pred.argmax(axis=1); true = np.bincount(target.astype(int), minlength=count)
            predicted = np.bincount(hard, minlength=count); tp = np.bincount(hard[hard==target], minlength=count)
            return 'macro_f1', float(np.mean(2*tp/np.maximum(true+predicted,1))), True
        early = lgb.early_stopping(100, first_metric_only=True, verbose=False)
        stop = lgb_deadline_callback(early, fit_end)
        estimator.fit(a, y, sample_weight=w, eval_set=[(b,yv)], eval_metric=macro,
            categorical_feature=cat, callbacks=[early, lgb.log_evaluation(0), stop])
        pred = estimator.predict_proba(c); metadata['best_iteration'] = int(estimator.best_iteration_)
        metadata['categorical_levels_fit_on'] = 'fit_only'
    elif method == 'catboost_ordered':
        from catboost import CatBoostClassifier
        a,b,c,cat = tree_frames(train, valid, query, 'catboost')
        class Deadline:
            def after_iteration(self, info): return time.monotonic() < fit_end
        estimator = CatBoostClassifier(**plan['cat_params'], thread_count=plan['threads'], random_seed=plan['seed'],
            loss_function='MultiClass', eval_metric='TotalF1:average=Macro;use_weights=false',
            task_type='CPU', allow_writing_files=False, verbose=False)
        estimator.fit(a, y, sample_weight=w, cat_features=cat, eval_set=(b,yv), use_best_model=True,
                      early_stopping_rounds=100, callbacks=[Deadline()])
        pred = estimator.predict_proba(c); metadata['best_iteration'] = int(estimator.get_best_iteration()+1)
        metadata['ordered_categorical_statistics'] = True
    elif method == 'tabm':
        adapter = Path(plan['tabm_adapter']); sys.path.insert(0, str(adapter.parent))
        spec = importlib.util.spec_from_file_location('manual_tabm_adapter', adapter)
        module = importlib.util.module_from_spec(spec); sys.modules[spec.name] = module; spec.loader.exec_module(module)
        import torch
        require(Path(torch.__file__).resolve().is_relative_to(Path(plan['tabm_runtime']['root'])), 'Wrong Torch runtime')
        result = module.fit_predict(train,y,valid,yv,query,n_classes=count,seed=plan['seed'],
            threads=plan['threads'],deadline=deadline,sample_weight=w)
        pred = result['prediction']; metadata.update(result['metadata'])
        metadata['torch_runtime'] = {'version':torch.__version__,'path':str(Path(torch.__file__).resolve())}
    else: raise ValueError('Undeclared method')
    require(time.monotonic() < deadline, 'Deadline before prediction publication')
    pred = probabilities(pred, len(query), count)
    output = root/'runs'/method
    np.savez_compressed(output/'predictions.npz', probability=pred)
    save(output/'result.json', {'status':'ok','method':method,'elapsed_seconds':time.monotonic()-started,
        'training_rows':len(train),'early_stop_rows':len(valid),'prediction_rows':len(query),
        'sample_weight_sha256':hashlib.sha256(w.astype('<f8').tobytes()).hexdigest(),
        'metadata':metadata,'class_order':plan['classes'],'confirmation_labels_supplied':False,
        'prediction_sha256':sha(output/'predictions.npz'),'cpu_affinity':sorted(os.sched_getaffinity(0))})


def summarize_method(root, plan, method):
    import numpy as np
    folder = root/'runs'/method; result = read(folder/'result.json')
    require(result.get('status') == 'ok' and result.get('prediction_sha256') == sha(folder/'predictions.npz'), 'Bad worker output')
    with np.load(folder/'predictions.npz', allow_pickle=False) as z: pred = probabilities(z['probability'], plan['prediction_offsets']['confirmation'][1], len(plan['classes']))
    offsets = plan['prediction_offsets']; ca,cb = offsets['calibration']; da,db = offsets['dev']
    # Selective NPZ access deliberately does not load the confirmation entry.
    with np.load(root/'observer_private/labels.npz', allow_pickle=False) as z:
        yc, yd = z['calibration'], z['dev']
    temp = fit_temperature(yc, pred[ca:cb]); calibrated = temperature(pred[da:db], temp)
    require(np.array_equal(calibrated.argmax(1), pred[da:db].argmax(1)), 'Temperature changed hard labels')
    return {'temperature':temp,'temperature_fit_partition':'calibration',
        'dev_raw':metrics(yd,pred[da:db],plan['classes']),
        'dev_calibrated':metrics(yd,calibrated,plan['classes']), 'confirmation_scored':False}


def run_one(protocol, method, cpus):
    plan, root = verify(protocol); require(method in plan['methods'], 'Undeclared method')
    require(not (root/'selection.json').exists(), 'Selection already frozen')
    if method == 'tabm':
        require(verify_runtime(plan['tabm_runtime']['inventory_path']) == plan['tabm_runtime']['root'], 'Runtime root changed')
    folder=root/'runs'/method; folder.mkdir(parents=True,exist_ok=False)
    (folder/'attempt_started.json').write_text(json.dumps({'created_unix':time.time(),'protocol_sha256':sha(protocol)}))
    started=time.monotonic(); deadline=started+plan['seconds_per_method']
    env={k:os.environ[k] for k in ('PATH','LANG','LC_ALL','LD_LIBRARY_PATH') if k in os.environ}
    env.update(PYTHONDONTWRITEBYTECODE='1',PYTHONUNBUFFERED='1',MANUAL_DEADLINE_MONOTONIC=str(deadline),
        OMP_NUM_THREADS=str(plan['threads']),OPENBLAS_NUM_THREADS=str(plan['threads']),
        MKL_NUM_THREADS=str(plan['threads']),NUMEXPR_NUM_THREADS=str(plan['threads']))
    env['PYTHONPYCACHEPREFIX'] = str(folder/'fresh_pycache')
    env['MPLCONFIGDIR'] = str(folder/'matplotlib_cache')
    if method == 'tabm': env['PYTHONPATH'] = plan['tabm_runtime']['root']
    def limits(): os.sched_setaffinity(0,cpus); os.nice(19)
    import psutil
    peak=0; reason=None
    with (folder/'launch.log').open('wb') as log:
        child=subprocess.Popen([sys.executable,str(Path(__file__).resolve()),'_worker','--protocol',str(protocol),
            '--method',method],env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True,preexec_fn=limits)
        while child.poll() is None:
            try:
                processes=[psutil.Process(child.pid),*psutil.Process(child.pid).children(recursive=True)]
                rss=sum(p.memory_info().rss for p in processes if p.is_running()); peak=max(peak,rss)
            except (psutil.NoSuchProcess,psutil.AccessDenied): pass
            if time.monotonic()>=deadline or peak>plan['memory_mb']*1024**2:
                reason='wall_limit' if time.monotonic()>=deadline else 'aggregate_memory_limit'
                os.killpg(child.pid,signal.SIGKILL);break
            time.sleep(.5)
        code=child.wait()
    receipt={'method':method,'completed':True,'returncode':code,'failure':reason,
        'wall_seconds':time.monotonic()-started,'peak_rss_mib':peak/1024**2,'cpus':cpus,
        'protocol_sha256':sha(protocol),'passed':False,'confirmation_scored':False}
    observer_started=time.monotonic()
    if code==0 and reason is None:
        try:
            receipt['development']=summarize_method(root,plan,method);receipt['passed']=True
            receipt['result_sha256']=sha(folder/'result.json');receipt['prediction_sha256']=sha(folder/'predictions.npz')
        except Exception as exc:receipt['failure']='observer_'+type(exc).__name__+': '+str(exc)[:400]
    elif receipt['failure'] is None:receipt['failure']='worker_exit_'+str(code)
    receipt['observer_seconds']=time.monotonic()-observer_started
    save(folder/'receipt.json',receipt)
    print(json.dumps({'method':method,'passed':receipt['passed'],'failure':receipt['failure'],
        'wall_seconds':receipt['wall_seconds'],'dev_macro_f1':receipt.get('development',{}).get('dev_raw',{}).get('macro_f1')}),flush=True)


def terminal(protocol):
    plan,root=verify(protocol,private=True);receipts={}
    for method in plan['methods']:
        folder=root/'runs'/method; receipt=read(folder/'receipt.json')
        require(receipt.get('method')==method and receipt.get('completed') is True and receipt.get('protocol_sha256')==sha(protocol),'Incomplete/foreign method receipt')
        if receipt.get('passed'):
            require(receipt['result_sha256']==sha(folder/'result.json') and receipt['prediction_sha256']==sha(folder/'predictions.npz'),'Changed result')
        receipts[method]=receipt
    return plan,root,receipts


def freeze_selection(args):
    plan,root,receipts=terminal(args.protocol)
    eligible=[m for m in plan['methods'] if receipts[m]['passed']]
    chosen=max(eligible,key=lambda m:receipts[m]['development']['dev_raw']['macro_f1']) if eligible else None
    save(root/'selection.json',{'selected_method':chosen,'protocol_sha256':sha(args.protocol),
        'receipt_sha256':{m:sha(root/'runs'/m/'receipt.json') for m in plan['methods']},
        'confirmation_read':False,'frozen_unix':time.time(),'selection_rule':plan['selection_rule']})
    print(json.dumps({'selected':chosen,'confirmation_read':False}))


def confirm(args):
    import numpy as np
    plan,root,receipts=terminal(args.protocol);selection=read(root/'selection.json')
    require(selection['protocol_sha256']==sha(args.protocol),'Foreign selection')
    require(all(selection['receipt_sha256'][m]==sha(root/'runs'/m/'receipt.json') for m in plan['methods']),'Changed selection inputs')
    save(root/'confirmation_started.json',{'selection_sha256':sha(root/'selection.json'),'started_unix':time.time()})
    with np.load(root/'observer_private/labels.npz',allow_pickle=False) as z:y=z['confirmation']
    left,right=plan['prediction_offsets']['confirmation'];rows={}
    for method,receipt in receipts.items():
        if not receipt['passed']:rows[method]={'status':'failed','failure':receipt['failure']};continue
        with np.load(root/'runs'/method/'predictions.npz',allow_pickle=False) as z:p=z['probability'][left:right]
        rows[method]={'status':'ok','raw':metrics(y,p,plan['classes']),
            'calibrated':metrics(y,temperature(p,receipt['development']['temperature']),plan['classes'])}
    save(root/'confirmation.json',{'protocol_sha256':sha(args.protocol),'selection_sha256':sha(root/'selection.json'),
        'selected_before_confirmation':selection['selected_method'],'methods':rows,'completed_unix':time.time(),
        'scope':'Training-only development confirmation; not official test, not model selection by these outcomes.'})
    print(json.dumps({'confirmation':str(root/'confirmation.json'),'selected':selection['selected_method']}))


def main():
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='command',required=True)
    prep=sub.add_parser('prepare');prep.add_argument('--source',type=Path,required=True);prep.add_argument('--output',type=Path,required=True)
    prep.add_argument('--target',default='attack_cat');prep.add_argument('--id-column',default='id');prep.add_argument('--seed',type=int,default=SEED)
    prep.add_argument('--tabm-runtime-inventory',type=Path,required=True)
    prep.add_argument('--tabm-adapter',type=Path,required=True);prep.add_argument('--tabm-files',nargs='*',type=Path,default=[])
    for name in ('run','run-all','freeze-selection','confirm','_worker'):
        q=sub.add_parser(name);q.add_argument('--protocol',type=Path,required=True)
        if name in ('run','_worker'):q.add_argument('--method',choices=METHODS,required=True)
        if name in ('run','run-all'):q.add_argument('--cpus',default='8-15')
    args=p.parse_args()
    if args.command=='prepare':prepare(args)
    elif args.command=='_worker':worker(args)
    elif args.command=='freeze-selection':freeze_selection(args)
    elif args.command=='confirm':confirm(args)
    else:
        a,b=map(int,args.cpus.split('-'));cpus=list(range(a,b+1))
        require(len(cpus)==8 and set(cpus)<=os.sched_getaffinity(0),'Exactly eight available CPUs required')
        plan,root=verify(args.protocol)
        for method in (plan['methods'] if args.command=='run-all' else [args.method]):
            if (root/'runs'/method/'receipt.json').is_file():continue  # Terminal attempts are never rerun.
            require(not (root/'runs'/method).exists(),'Partial attempt: manual diagnosis, never silent retry')
            run_one(args.protocol.resolve(),method,cpus)


if __name__=='__main__':main()
