"""Explicit CPU-only one-epoch train/refit contracts, never original data."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import time

import numpy as np
import pandas as pd

import source_adapter as a


def main():
    parser = argparse.ArgumentParser(); parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args(); args.output.mkdir(parents=True, exist_ok=False)
    start = time.monotonic(); cpu_start = time.process_time()
    results = []
    try:
        rng = np.random.default_rng(7601)
        y = np.repeat(np.arange(2), 32).astype(np.int64)
        x = pd.DataFrame({'signal': y + rng.normal(0, .04, len(y)),
            'noise_a': rng.normal(size=len(y)), 'noise_b': rng.normal(size=len(y)),
            'category': np.where(y == 0, 'a', 'b')})
        vy = np.repeat(np.arange(2), 8).astype(np.int64)
        vx = pd.DataFrame({'signal': vy + rng.normal(0, .04, len(vy)),
            'noise_a': rng.normal(size=len(vy)), 'noise_b': rng.normal(size=len(vy)),
            'category': np.where(vy == 0, 'a', 'b')})
        for family in ('tabnet', 'cnn_bilstm'):
            family_start = time.monotonic()
            search = a.fit_model(x, y, vx, vy, family=family, n_classes=2,
                seed=7601, threads=1, seconds=15, device='cpu', search_epochs=1)
            assert search['metadata']['epochs_completed'] == 1
            assert search['metadata']['best_epoch'] == 1
            prediction = a.predict_model(search, vx)
            folder = args.output / family
            a.save_model(search, folder)
            loaded = a.load_model(folder)
            np.testing.assert_allclose(prediction, a.predict_model(loaded, vx), rtol=1e-6, atol=1e-7)
            refit = a.fit_model(x, y, None, None, family=family, n_classes=2,
                seed=7601, threads=1, seconds=15, device='cpu', locked_epochs=1)
            assert refit['metadata']['full_refit_completed'] is True
            assert refit['metadata']['epochs_completed'] == 1
            a.check_probabilities(a.predict_model(refit, vx), len(vx), 2)
            refit_folder = args.output / (family + '_refit')
            a.save_model(refit, refit_folder)
            a.check_probabilities(a.predict_model(a.load_model(refit_folder), vx), len(vx), 2)
            results.append({'family': family, 'search_completed_epochs':1, 'refit_completed_epochs':1,
                'search_reload_prediction_equal':True, 'full_refit_completed':True,
                'refit_reload_prediction_contract':True, 'device':'cpu','threads':1,
                'wall_seconds':time.monotonic()-family_start})
        status = 'PASS'; error = None
    except Exception as exc:
        status = 'FAIL'; error = {'type':type(exc).__name__, 'message':str(exc)}
    result = {'status':status,'purpose':'one-epoch functional contract, not model-quality research',
        'original_rows_used':0,'external_labels_read':False,'gpu_used':False,'synthetic_fit_rows':64,
        'synthetic_validation_rows':16,'families':results,'error':error,
        'elapsed_wall_seconds':time.monotonic()-start,'cpu_seconds':time.process_time()-cpu_start,
        'nice':os.getpriority(os.PRIO_PROCESS,0),'cpu_affinity':sorted(os.sched_getaffinity(0)),
        'source_adapter_sha256':hashlib.sha256(Path(a.__file__).read_bytes()).hexdigest()}
    (args.output/'receipt.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result))
    if status != 'PASS': raise SystemExit(1)


if __name__ == '__main__': main()
