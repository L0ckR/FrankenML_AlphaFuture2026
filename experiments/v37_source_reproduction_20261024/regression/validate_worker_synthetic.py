"""Bounded synthetic worker/refit/reload check; never reads original task data."""
import argparse
import json
from pathlib import Path
import time

import adapter
import run_reproduction as runner
from test_adapter import synthetic


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(exist_ok=False)
    frame, target = synthetic()
    recipe = {'name': 'synthetic_lightgbm', 'family': 'lightgbm',
              'params': {'n_estimators': 3, 'num_leaves': 3, 'min_child_samples': 2}}
    common = dict(seed=1, threads=1, max_seconds=45,
        task_metadata={'time_column': 'period', 'execution_device': 'cpu',
                       'preprocessing_cache': str(output / 'cache')})
    started = time.monotonic()
    observer, primary = runner.run_child(output / 'primary', dict(common,
        X_fit=frame.iloc[:24], y_fit=target[:24], X_stop=frame.iloc[24:], y_stop=target[24:],
        X_query={'empty': frame.iloc[:0]}, recipe=recipe, refit=False), 45)
    if observer['status'] != 'PASS':
        raise RuntimeError('Synthetic primary failed; raw worker receipt preserved')
    query = frame.iloc[:3].copy()
    query['period'] = 4
    observer, refit = runner.run_child(output / 'refit', dict(common,
        X_fit=frame, y_fit=target, X_stop=None, y_stop=None, X_query={'test': query},
        recipe=adapter.lock_recipe_for_refit(recipe, primary['result']), refit=True), 45)
    if observer['status'] != 'PASS':
        raise RuntimeError('Synthetic refit failed; raw worker receipt preserved')
    for receipt in (primary, refit):
        if not receipt['serialized_predictions_verified']:
            raise RuntimeError('Serialized predictions were not verified')
        if receipt['result']['metadata']['preprocessor']['imputer_fitted_estimators'] <= 0:
            raise RuntimeError('Learned imputer did not actually train estimators')
    proof = {'status': 'PASS', 'model_fits': 2, 'full_refits': 1,
        'original_task_data_read': False, 'external_labels_or_predictions_read': False, 'API_calls': 0,
        'scope': '36-row synthetic CPU LightGBM 3-round worker fit/refit and durable reload; source 200-tree learned imputer; not full-capacity published portfolio or GPU validation',
        'wall_seconds': time.monotonic()-started,
        'primary_receipt_sha256': runner.sha(output/'primary/receipt.json'),
        'refit_receipt_sha256': runner.sha(output/'refit/receipt.json'),
        'adapter_sha256': runner.sha(Path(adapter.__file__)),
        'controller_sha256': runner.sha(Path(runner.__file__)),
        'validator_sha256': runner.sha(__file__), 'serialized_predictions_verified': True,
        'primary_rows': primary['result']['metadata']['actual_training_rows'],
        'full_refit_rows': refit['result']['metadata']['actual_training_rows'],
        'primary_imputer_estimators': primary['result']['metadata']['preprocessor']['imputer_fitted_estimators'],
        'refit_imputer_estimators': refit['result']['metadata']['preprocessor']['imputer_fitted_estimators']}
    with (output/'summary.json').open('x') as file:
        json.dump(proof, file, indent=2)
    print(json.dumps(proof))


if __name__ == '__main__':
    main()
