import copy
import json
from pathlib import Path
import pickle
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
import adapter as a
import run_reproduction as runner


def synthetic(n=36):
    rng = np.random.default_rng(73)
    X = pd.DataFrame({'State_Factor': ['State_1'] * n,
        'facility_type': ['Office_Uncategorized'] * n, 'year_built': 1990 + np.arange(n) % 3,
        'floor_area': 1000 + np.arange(n) % 3, 'energy_star_rating': 50. + rng.normal(size=n),
        'period': 1 + np.arange(n) // 12})
    for group in a.WEATHER_GROUPS:
        for index, column in enumerate(group):
            X[column] = rng.normal(size=n) + index
    X.loc[::7, 'energy_star_rating'] = np.nan
    y = 10 + np.arange(n) % 3 + .5 * X.period.to_numpy()
    return X, y


class SourceAdapterTests(unittest.TestCase):
    def test_exact_recorded_source_recipe(self):
        recipes = a.initial_candidates()
        self.assertEqual(len(recipes), 4)
        self.assertEqual([r['params'].get('iterations', r['params'].get('n_estimators')) for r in recipes[:3]], [5000]*3)
        self.assertEqual(recipes[3]['params']['hidden_layer_sizes'], [200,200])
        self.assertEqual(recipes[3]['params']['learning_rate_init'], .013)
        self.assertEqual(len(a.MODEL_COLUMNS), 11)
        self.assertEqual([len(g) for g in a.WEATHER_GROUPS], [6,6])

    def test_source_filter_is_explicit_and_schema_fails_closed(self):
        X,y = synthetic()
        X.loc[0, 'State_Factor'] = 'State_6'
        X.loc[1, 'year_built'] = 1800
        X.loc[2, 'year_built'] = np.nan
        mask = a.source_training_mask(X)
        self.assertEqual(mask[:3].tolist(), [False,False,True])
        p = a.SourcePreprocessor(time_column='period', imputer_trees=2, imputer_iterations=2)
        with self.assertRaisesRegex(ValueError, 'missing required'):
            p.fit_transform(X.drop(columns='floor_area'),y)
        with self.assertRaisesRegex(ValueError, 'Target must'):
            p.fit_transform(X.assign(site_eui=y),y)

    def test_actual_small_preprocessor_fit_and_query_freeze(self):
        X,y = synthetic()
        p = a.SourcePreprocessor(time_column='period', imputer_trees=2, imputer_iterations=2)
        values, target = p.fit_transform(X,y)
        self.assertEqual(values.shape, (36,11))
        self.assertTrue(np.isfinite(values).all())
        query = X.iloc[:6].copy(); query['period'] = 4
        query.loc[query.index[0], 'facility_type'] = 'Unseen'
        before = pickle.dumps(p)
        pred = p.transform(query)
        np.testing.assert_allclose(pred[:1], p.transform(query.iloc[:1]), rtol=1e-10, atol=1e-10)
        self.assertEqual(pickle.dumps(p), before)
        self.assertEqual(p.transform(query.iloc[:0]).shape, (0,11))
        self.assertEqual(p.metadata_['imputer_trees'], 2)
        self.assertEqual(p.metadata_['filtered_rows'], 0)
        self.assertGreater(p.metadata_['imputer_iterations_completed'],0)
        self.assertGreater(p.metadata_['imputer_fitted_estimators'],0)
        self.assertFalse(p.imputer_.keep_empty_features)

    def test_empty_history_column_is_stable_without_disabling_learned_imputer(self):
        X,y=synthetic();X['floor_area']=1000+np.arange(len(X))
        p=a.SourcePreprocessor(time_column='period',imputer_trees=2,imputer_iterations=2)
        matrix,_=p.fit_transform(X,y)
        index=a.MODEL_COLUMNS.index('building_ID')
        self.assertIn('building_ID',p.metadata_['empty_imputer_columns'])
        np.testing.assert_array_equal(matrix[:,index],0)
        query=X.iloc[:3].copy();query['period']=4
        np.testing.assert_array_equal(p.transform(query)[:,index],0)
        self.assertGreater(len(p.imputer_.imputation_sequence_),0)

    def test_target_encoding_stage_excludes_same_and_future_periods(self):
        X,y = synthetic()
        p = a.SourcePreprocessor(time_column='period', imputer_trees=2, imputer_iterations=2)
        p.fit_transform(X,y)
        old = p._raw_matrix(X)
        altered = y.copy(); altered[X.period.to_numpy() >= 2] += 999
        q = a.SourcePreprocessor(time_column='period', imputer_trees=2, imputer_iterations=2)
        q.fit_transform(X,altered)
        new = q._raw_matrix(X)
        # The named supervised means themselves are causal. The subsequent
        # learned imputer is fit on all fit-only transformed rows, as documented.
        positions = [a.MODEL_COLUMNS.index(c) for c in ('State_Factor','facility_type','building_class','building_ID')]
        np.testing.assert_allclose(old[:24,positions], new[:24,positions], equal_nan=True)
        self.assertTrue(np.isnan(old[:12,positions]).all())
        self.assertFalse(np.allclose(old[24:,positions],new[24:,positions],equal_nan=True))

    def test_cache_identity_binds_labels_row_order_and_code(self):
        X,y = synthetic()
        with tempfile.TemporaryDirectory() as tmp:
            # Explicitly small preprocessing capacity for the synthetic test;
            # production study calls retain200trees/10iterations and distinct keys.
            _,first,_,meta = a.cached_preprocessing(X,y,time_column='period',seed=1,threads=1,cache_dir=tmp, imputer_trees=2, imputer_iterations=2)
            _,second,_,reuse = a.cached_preprocessing(X,y,time_column='period',seed=1,threads=1,cache_dir=tmp, imputer_trees=2, imputer_iterations=2)
            self.assertFalse(meta['reused']); self.assertTrue(reuse['reused'])
            np.testing.assert_array_equal(first,second)
            self.assertNotEqual(a.digest_frame(X),a.digest_frame(X.iloc[::-1]))
            path = Path(tmp)/(meta['key']+'.pkl'); path.write_bytes(path.read_bytes()+b'changed')
            with self.assertRaisesRegex(ValueError, 'checksum'):
                a.cached_preprocessing(X,y,time_column='period',seed=1,threads=1,cache_dir=tmp, imputer_trees=2, imputer_iterations=2)

    def test_equal_vote_requires_all_four(self):
        predictions = {r['name']: np.array([i,2*i],float) for i,r in enumerate(a.initial_candidates())}
        vote, weights = a.source_vote(predictions)
        np.testing.assert_allclose(vote,[1.5,3.])
        self.assertEqual(set(weights.values()),{.25})
        predictions.pop(next(iter(predictions)))
        with self.assertRaisesRegex(ValueError,'all four'):
            a.source_vote(predictions)

    def test_refit_mlp_uses_locked_epochs_all_supplied_rows(self):
        recipe = a.lock_recipe_for_refit(a.initial_candidates()[3],{'best_iteration':17})
        model = a.make_estimator(recipe, seed=1,threads=1,execution_device='cpu',refit=True)
        self.assertFalse(model.early_stopping)
        self.assertEqual(model.max_iter,17)
        self.assertGreater(model.n_iter_no_change,model.max_iter)
        with self.assertRaisesRegex(ValueError,'locked'):
            a.make_estimator(a.initial_candidates()[3], seed=1,threads=1,execution_device='cpu',refit=True)

    def test_partition_contract_is_exact_no_resplit(self):
        valid={'train_indices':[0,1], 'valid_indices':[2,3], 'confirmation_indices':[], 'excluded_indices':[]}
        np.testing.assert_array_equal(runner.partitions(valid,4)['valid_indices'],[2,3])
        bad=copy.deepcopy(valid); bad['valid_indices']=[1,3]
        with self.assertRaisesRegex(ValueError,'disjoint'):
            runner.partitions(bad,4)
        with self.assertRaisesRegex(ValueError,'cover'):
            runner.partitions(valid,5)


if __name__ == '__main__':
    unittest.main()
