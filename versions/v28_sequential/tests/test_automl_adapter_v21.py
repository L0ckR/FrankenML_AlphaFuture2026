"""Fixed-split AutoML adapter contracts; mocks/synthetic data, no API/outer data."""
from contextlib import contextmanager
import importlib.util
import json
from pathlib import Path
import pickle
import subprocess
import sys
import tempfile
import time
from types import SimpleNamespace, ModuleType
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

PATH = Path(__file__).resolve().parents[1] / 'scripts/benchmark_v21_automl.py'
SPEC = importlib.util.spec_from_file_location('automl_adapter_v21', PATH)
adapter = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(adapter)
PREP_PATH = PATH.with_name('prepare_v21_comparison_inputs.py')
PREP_SPEC = importlib.util.spec_from_file_location('v21_input_preparation_test', PREP_PATH)
prepare = importlib.util.module_from_spec(PREP_SPEC)
PREP_SPEC.loader.exec_module(prepare)


def fixture(base, task='regression'):
    case = base / 'case'
    (case / 'data').mkdir(parents=True)
    frame = pd.DataFrame({'row_id': [str(i) for i in range(12)], 'x': np.arange(12),
                          'text': ['word '+str(i) for i in range(12)], 'group': ['g'+str(i) for i in range(12)]})
    target = np.arange(12, dtype=float) if task == 'regression' else np.array(['red', 'blue']*6)
    pd.concat([frame, pd.Series(target, name='target')], axis=1).to_csv(case/'data/train.csv', index=False)
    test = frame.iloc[:3].copy()
    test.row_id = ['out0', 'out1', 'out2']
    test.to_csv(case/'data/test.csv', index=False)
    sample = test[['row_id']].copy()
    sample['target'] = 0
    sample.to_csv(case/'data/sample_submission.csv', index=False)
    pd.DataFrame({'feature': ['row_id', 'x', 'text', 'group', 'target'],
                  'role': ['id', 'feature', 'feature', 'group', 'target'],
                  'dtype': ['string', 'numeric', 'text', 'string', 'numeric']}).to_csv(case/'data/data_dictionary.csv', index=False)
    (case/'task.md').write_text('Synthetic contract fixture, not a benchmark.\n')
    meta = {'task_type': task, 'metric': 'rmse' if task == 'regression' else 'macro_f1',
            'target': 'target', 'id_columns': ['row_id'], 'group_column': 'group',
            'text_columns': ['text'], 'class_labels': None if task == 'regression' else ['red', 'blue']}
    adapter.write_new(case/'metadata.json', meta)
    split = {'schema_version': 1, 'train_indices': list(range(6)), 'valid_indices': [6, 7, 8],
             'confirmation_indices': [9, 10], 'excluded_indices': [11],
             'source_train_sha256': adapter.sha(case/'data/train.csv')}
    split_path = base/'split.json'
    adapter.write_new(split_path, split)
    request = {'backend': 'flaml', 'case_directory': str(case), 'split_path': str(split_path),
               'split_sha256': adapter.sha(split_path),
               'input_sha256': {f: adapter.sha(case/f) for f in adapter.INPUT_FILES},
               'seconds': 5, 'threads': 1, 'seed': 7, 'max_trials': 2, 'estimators': ['lgbm']}
    return request, frame, split, meta


def shared_fixture(base):
    raw, frame, split, meta = fixture(base, task='classification')
    archive = base/'pinned_archive.zip';archive.write_bytes(b'synthetic archive identity fixture; never executed')
    raw['shared_loader_archive'] = str(archive)
    raw['shared_loader_archive_sha256'] = adapter.sha(archive)
    X = pd.DataFrame({'nominal':pd.Categorical(['001','1',None]*4, categories=['001','1']),
                      'number':np.array([1.,np.nan,3.]*4)})
    X.attrs['text_columns'] = []
    X_test = X.iloc[:3].copy().reset_index(drop=True)
    X_test['nominal'] = pd.Categorical(['001','new',None], categories=['001','new'])
    ids = frame[['row_id']].copy()
    test_ids = pd.DataFrame({'row_id':['out0','out1','out2']})
    sample = test_ids.copy();sample['target']=0
    bundle = {'X':X,'X_test':X_test,'y':np.array([0,1]*6,dtype=np.int64),
        'metadata':meta,'classes':['red','blue'],'sample':sample,'text_columns':[],
        'task_metadata':{'group_column':'group','text_columns':[]},
        'groups':frame['group'].to_numpy(),'test_groups':np.array(['a','b','c']),
        'train_ids':ids,'test_ids':test_ids,'split_validation_frame':frame[['group']].copy()}
    directory=base/'contract';directory.mkdir()
    matrix=directory/'loader_matrices.pkl'
    matrix.write_bytes(pickle.dumps(bundle,protocol=5))
    contract={'schema_version':1,'source_archive_sha256':raw['shared_loader_archive_sha256'],
        'source_input_sha256':raw['input_sha256'],'split_sha256':raw['split_sha256'],
        'engine_split_hash':'a'*64,'preparer_sha256':adapter.sha(PREP_PATH),
        'outer_labels_read':False,'models_fitted':0,'provider_calls':0,
        'matrix_bundle':{'path':str(matrix),'sha256':adapter.sha(matrix),
            'format':'trusted_local_pandas_numpy_pickle_protocol5'},
        'matrix_signature':prepare.bundle_signature(bundle),'canonical_metadata':meta}
    contract_path=directory/'input_contract.json';adapter.write_new(contract_path,contract)
    raw.update(input_contract_path=str(contract_path),input_contract_sha256=adapter.sha(contract_path))
    return raw,bundle,contract


class AdapterTests(unittest.TestCase):
    def test_shared_matrix_preserves_exact_categories_missing_attrs_ids_and_class_order(self):
        with tempfile.TemporaryDirectory() as tmp:
            raw,expected,_=shared_fixture(Path(tmp))
            loaded=adapter.load_inputs(adapter.validate_request(raw))
            for key in ('X','X_test','train_ids','test_ids','sample'):
                pd.testing.assert_frame_equal(loaded[key],expected[key],check_categorical=True)
            self.assertEqual(loaded['X'].attrs,expected['X'].attrs)
            self.assertEqual(list(loaded['X']['nominal'].cat.categories),['001','1'])
            self.assertTrue(pd.isna(loaded['X']['nominal'].iloc[2]))
            self.assertEqual(loaded['classes'],['red','blue'])
            self.assertTrue(loaded['shared_loader_evidence']['exact_loader_matrix_verified'])

    def test_shared_matrix_all_fields_and_every_identity_are_required(self):
        for kind in ('missing_field','archive','split','bundle','signature','preparer'):
            with self.subTest(kind=kind), tempfile.TemporaryDirectory() as tmp:
                raw,bundle,contract=shared_fixture(Path(tmp))
                path=Path(raw['input_contract_path'])
                if kind=='missing_field':
                    del raw['shared_loader_archive_sha256']
                    with self.assertRaisesRegex(ValueError,'required together'):
                        adapter.validate_request(raw)
                    continue
                if kind=='archive':Path(raw['shared_loader_archive']).write_bytes(b'changed')
                elif kind=='split':contract['split_sha256']='0'*64
                elif kind=='bundle':Path(contract['matrix_bundle']['path']).write_bytes(b'not trusted pickle')
                elif kind=='signature':contract['matrix_signature']['X']['attrs']={}
                elif kind=='preparer':contract['preparer_sha256']='0'*64
                path.write_text(json.dumps(contract));raw['input_contract_sha256']=adapter.sha(path)
                with self.assertRaises(ValueError):adapter.load_inputs(adapter.validate_request(raw))

    def test_shared_signature_detects_nominal_type_changes_even_with_same_values(self):
        with tempfile.TemporaryDirectory() as tmp:
            raw,bundle,contract=shared_fixture(Path(tmp))
            bundle['X']['nominal']=bundle['X']['nominal'].astype(object)
            matrix=Path(contract['matrix_bundle']['path']);matrix.write_bytes(pickle.dumps(bundle,protocol=5))
            contract['matrix_bundle']['sha256']=adapter.sha(matrix)
            path=Path(raw['input_contract_path']);path.write_text(json.dumps(contract))
            raw['input_contract_sha256']=adapter.sha(path)
            with self.assertRaisesRegex(ValueError,'dtypes'):
                adapter.load_inputs(adapter.validate_request(raw))

    def test_request_rejects_unbounded_unknown_or_pretrained_controls(self):
        with tempfile.TemporaryDirectory() as tmp:
            raw, _, _, _ = fixture(Path(tmp))
            request = adapter.validate_request(raw)
            self.assertEqual(request['estimators'], ['lgbm'])
            for changes in ({'estimators': ['transformer']}, {'estimators': ['auto']}, {'seconds': True},
                            {'threads': 0}, {'memory_mb': -1}, {'max_trials': 0}, {'max_trials': 1}, {'require_full_refit': 'true'},
                            {'unknown': 1}, {'cpus': [15, 15]}, {'adapter_sha256': '0'*64}):
                with self.subTest(changes=changes), self.assertRaises(ValueError):
                    adapter.validate_request({**raw, **changes})

    def test_exact_metric_keeps_declared_absent_classes_and_original_scale(self):
        self.assertAlmostEqual(adapter.exact_metric([0,0], [0,0], 'macro_f1', 3), 1/3)
        self.assertAlmostEqual(adapter.exact_metric([0,2], [[.8,.1,.1],[.1,.1,.8]], 'macro_f1', 3, probabilities=True), 2/3)
        self.assertAlmostEqual(adapter.exact_metric([1,4], [2,6], 'rmse'), np.sqrt(2.5))
        for prediction in ([np.nan,0], [0,4], [0,.2]):
            with self.subTest(prediction=prediction), self.assertRaises(ValueError):
                adapter.exact_metric([0,1], prediction, 'macro_f1', 2)

    def test_split_rejects_overlap_unaccounted_rows_boolean_and_cross_groups(self):
        with tempfile.TemporaryDirectory() as tmp:
            _, frame, split, meta = fixture(Path(tmp))
            self.assertEqual(len(adapter.validate_split(split, frame, meta)['train_indices']), 6)
            for change in ({'valid_indices': [0,6,7]}, {'excluded_indices': []}, {'train_indices': [True,1]},
                           {'outer_y': [1,2]}, {'valid_indices': [6,7,99]}):
                with self.subTest(change=change), self.assertRaises(ValueError):
                    adapter.validate_split({**split, **change}, frame, meta)
            frame.loc[7,'group'] = frame.loc[0,'group']
            with self.assertRaisesRegex(ValueError, 'group'):
                adapter.validate_split(split, frame, meta)

    def test_time_split_is_strict_and_confirmation_future_not_resplit(self):
        with tempfile.TemporaryDirectory() as tmp:
            _, frame, split, meta = fixture(Path(tmp))
            meta['time_column'] = 'x'
            adapter.validate_split(split, frame, meta)
            frame.loc[9,'x'] = 3
            with self.assertRaisesRegex(ValueError, 'Confirmation'):
                adapter.validate_split(split, frame, meta)
            frame.loc[9,'x'] = 9
            frame.loc[6,'x'] = 5
            with self.assertRaisesRegex(ValueError, 'chronology'):
                adapter.validate_split(split, frame, meta)

    def test_inputs_exclude_ids_groups_and_keep_text_as_declared_category(self):
        with tempfile.TemporaryDirectory() as tmp:
            raw, _, _, _ = fixture(Path(tmp), task='classification')
            data = adapter.load_inputs(adapter.validate_request(raw))
            self.assertEqual(data['X'].columns.tolist(), ['x','text'])
            self.assertEqual(data['classes'], ['red','blue'])
            np.testing.assert_array_equal(data['y'], [0,1]*6)
            self.assertEqual(data['text_columns'], ['text'])
            self.assertEqual(len(data['indices']['confirmation_indices']), 2)
            self.assertNotIn('evaluator', raw)

    def test_seals_and_split_training_identity_checked_before_fit(self):
        with tempfile.TemporaryDirectory() as tmp:
            raw, _, split, _ = fixture(Path(tmp))
            request = adapter.validate_request(raw)
            split['source_train_sha256'] = '0'*64
            Path(request['split_path']).write_text(json.dumps(split))
            with self.assertRaisesRegex(ValueError, 'split hash'):
                adapter.load_inputs(request)
            request['split_sha256'] = adapter.sha(request['split_path'])
            with self.assertRaisesRegex(ValueError, 'training file'):
                adapter.load_inputs(request)

    def test_missing_primary_class_fails_without_seed_retry(self):
        with tempfile.TemporaryDirectory() as tmp:
            raw, _, split, _ = fixture(Path(tmp), task='classification')
            split.update(train_indices=[0,2,4,6], valid_indices=[1,3,5,7,8], confirmation_indices=[9,10], excluded_indices=[11])
            Path(raw['split_path']).write_text(json.dumps(split))
            raw['split_sha256'] = adapter.sha(raw['split_path'])
            with self.assertRaisesRegex(ValueError, 'lacks a declared class'):
                adapter.load_inputs(adapter.validate_request(raw))

    def test_exact_flaml_record_required_not_similar_recipe(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'log.jsonl'
            row = {'record_id':0,'learner':'lgbm','validation_loss':.2,'sample_size':40,'config':{'n_estimators':4}}
            path.write_text(json.dumps(row)+'\n'+json.dumps({'curr_best_record_id':0})+'\n')
            best, count = adapter.select_flaml_record(path, 'lgbm', .2, {'n_estimators':4})
            self.assertEqual(best['record_id'],0);self.assertEqual(count,1)
            with self.assertRaises(ValueError):adapter.select_flaml_record(path,'lgbm',.2,{'n_estimators':5})

    def test_flaml_search_uses_exact_indices_refit_uses_all_rows(self):
        calls = []
        observations = []
        class Fake:
            refit_config = {'n_estimators':4}
            def __init__(self, **kwargs): pass
            def fit(self, **kwargs):
                calls.append(('fit',kwargs))
                self.best_estimator, self.best_loss, self.best_config = 'lgbm', 1., {'n_estimators':4}
                Path(kwargs['log_file_name']).write_text(json.dumps({'record_id':0,'learner':'lgbm',
                    'validation_loss':1.,'sample_size':len(kwargs['X_train']),'config':self.best_config})+'\n')
            def predict(self, X):return np.zeros(len(X))
            def retrain_from_log(self, log, **kwargs):
                calls.append(('refit',kwargs));observations.append({'completed':True,
                    'training_rows':len(kwargs['X_train']),'target_rows':len(kwargs['y_train']),
                    'estimator':'lgbm','config':self.refit_config})
        @contextmanager
        def observed():yield observations
        with tempfile.TemporaryDirectory() as tmp:
            raw, _, _, _ = fixture(Path(tmp))
            request=adapter.validate_request(raw);data=adapter.load_inputs(request)
            fake_module=ModuleType('flaml');fake_module.AutoML=Fake
            state_module=ModuleType('flaml.automl.state')
            state_module.AutoMLState=SimpleNamespace(sanitize=lambda config:dict(config))
            with patch.dict(sys.modules,{'flaml':fake_module,'flaml.automl.state':state_module}), patch.object(adapter,'observe_flaml_refit',observed):
                valid,test,report=adapter.run_flaml(data,request,Path(tmp),time.monotonic()+5)
            search=calls[0][1];refit=calls[1][1]
            np.testing.assert_array_equal(search['X_train']['x'], np.arange(6))
            np.testing.assert_array_equal(search['X_val']['x'], [6,7,8])
            np.testing.assert_array_equal(refit['X_train']['x'], np.arange(12))
            self.assertFalse(search['retrain_full']);self.assertFalse(search['sample']);self.assertFalse(search['auto_augment'])
            self.assertEqual(search['eval_method'],'holdout');self.assertTrue(refit['train_full'])
            self.assertEqual(refit['split_type'], 'uniform')
            self.assertIn('unused_for_selection_or_scoring', report['refit_administrative_split'])
            self.assertTrue(report['full_refit']);self.assertEqual(report['confirmation_rows_used_during_search'],0)
            Fake.refit_config = {'n_estimators':5}
            observations.clear()
            mismatch = Path(tmp)/'mismatch';mismatch.mkdir()
            with patch.dict(sys.modules,{'flaml':fake_module,'flaml.automl.state':state_module}), patch.object(adapter,'observe_flaml_refit',observed):
                with self.assertRaisesRegex(RuntimeError, 'exact selected'):
                    adapter.run_flaml(data,request,mismatch,time.monotonic()+5)

    def test_malformed_child_results_and_missing_hashes_retain_failure_receipts(self):
        for content in ('{"status":', '[]', '{"status":"ok"}'):
            with self.subTest(content=content), tempfile.TemporaryDirectory() as tmp:
                raw, _, _, _ = fixture(Path(tmp));out=Path(tmp)/'out'
                def launch(*args, **kwargs):
                    (out/'result.json').write_text(content)
                    return SimpleNamespace(wait=lambda **kwargs:0)
                with patch.object(adapter.subprocess,'Popen',side_effect=launch):
                    receipt=adapter.run(raw,out)
                self.assertFalse(receipt['passed']);self.assertTrue(receipt['failure_retained'])
                self.assertEqual(receipt['result_sha256'],adapter.sha(out/'result.json'))
                self.assertTrue((out/'harness_receipt.json').is_file())
                if content != '{"status":"ok"}':
                    self.assertIsNotNone(receipt['result_read_error'])

    def test_lama_requested_full_refit_fails_before_import(self):
        with self.assertRaisesRegex(ValueError, 'no supported public'):
            adapter.run_lightautoml({}, {'require_full_refit':True}, Path('.'), time.monotonic()+1)

    def test_lama_settings_disable_hidden_folds_roles_and_pretrained_paths(self):
        settings=adapter.lama_settings({'threads':1,'memory_mb':1024,'seed':7,
            'estimators':['lgb','lgb_tuned'],'max_trials':2},5.)
        self.assertIsNone(settings['reader_params']['cv'])
        self.assertFalse(settings['reader_params']['advanced_roles'])
        self.assertFalse(settings['nested_cv']);self.assertFalse(settings['selection'])
        self.assertIn('not_TabularAutoML',settings['assembly'])
        self.assertEqual(settings['model_folds'],1)

    def test_supervisor_timeout_is_failure_and_output_cannot_be_reused(self):
        with tempfile.TemporaryDirectory() as tmp:
            raw, _, _, _=fixture(Path(tmp));out=Path(tmp)/'out'
            fake=SimpleNamespace(pid=987654,wait=unittest.mock.Mock(side_effect=[subprocess.TimeoutExpired('child',5),0]))
            with patch.object(adapter.subprocess,'Popen',return_value=fake) as popen, patch.object(adapter.os,'killpg') as kill:
                receipt=adapter.run(raw,out)
            self.assertTrue(receipt['timed_out']);self.assertFalse(receipt['passed'])
            self.assertTrue(receipt['failure_retained']);self.assertIsNone(receipt['outer_metrics'])
            self.assertEqual(popen.call_args.kwargs['env'].get('HOME'), adapter.os.environ.get('HOME'))
            self.assertEqual(receipt['memory_enforcement'], 'RLIMIT_AS_per_process_virtual_address_space_not_aggregate_process_tree_RSS')
            self.assertNotIn('HOME', adapter.read_json(out/'request.json'))
            kill.assert_called_once_with(987654,adapter.signal.SIGTERM)
            with self.assertRaises(FileExistsError):adapter.run(raw,out)


if __name__=='__main__':
    unittest.main()
