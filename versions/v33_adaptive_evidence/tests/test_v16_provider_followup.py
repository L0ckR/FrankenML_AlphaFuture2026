"""Provider continuation retains origin identity and seals all runs before labels."""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import run_v16_provider_followup as followup


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, sort_keys=True) + '\n')


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


class OriginReceiptTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.protocol = {
            'cases': {'one': {}, 'two': {}},
            'archive': '/unused/current.zip',
            'previous_archive': '/unused/previous.zip',
            'archive_sha256': 'current-archive',
            'previous_archive_sha256': 'previous-archive',
        }
        self.protocol_path = self.root / 'original/protocol.json'
        write_json(self.protocol_path, self.protocol)

    def origin(self, case='one', mode='offline', *, passed=False, prediction=False):
        directory = self.protocol_path.parent / 'runs' / mode / case
        path = directory / 'task/submission.csv'
        if prediction:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text('row_id,target\na,1\nb,2\n')
        receipt = {
            'completed': True,
            'protocol_sha256': sha256(self.protocol_path),
            'case': case,
            'mode': mode,
            'archive_sha256': self.protocol['previous_archive_sha256' if mode == 'previous_offline'
                                            else 'archive_sha256'],
            'outer_labels_opened': False,
            'submission_sha256': sha256(path) if prediction else None,
        }
        write_json(directory / 'prediction_freeze.json', receipt)
        write_json(directory / 'result.json', {
            **receipt, 'passed_pre_outer': passed, 'wall_seconds': 0,
            'report': {}, 'llm_audit': {'passed': passed},
        })
        return directory

    def test_origin_returns_original_artifact_paths_and_independent_hashes(self):
        directory = self.origin(passed=True, prediction=True)
        with patch('numpy.load') as labels:
            origin = followup.origin_receipt(self.protocol_path, self.protocol, 'one', 'offline')
        labels.assert_not_called()
        for key, filename in [('result', 'result.json'), ('receipt', 'prediction_freeze.json'),
                              ('prediction', 'task/submission.csv')]:
            self.assertEqual(Path(origin[key + '_path']), directory / filename)
            self.assertEqual(origin[key + '_sha256'], sha256(directory / filename))
        self.assertEqual(origin['result']['protocol_sha256'], sha256(self.protocol_path))
        self.assertEqual(origin['receipt']['protocol_sha256'], sha256(self.protocol_path))

    def test_failed_completion_without_prediction_is_retained(self):
        self.origin()
        with patch('numpy.load') as labels:
            origin = followup.origin_receipt(self.protocol_path, self.protocol, 'one', 'offline')
        labels.assert_not_called()
        self.assertFalse(origin['result']['passed_pre_outer'])
        self.assertIsNone(origin['prediction_sha256'])

    def test_each_result_and_receipt_must_match_original_protocol_case_mode_archive(self):
        invalid = {'protocol_sha256': 'continuation-protocol-hash', 'case': 'two',
                   'mode': 'adaptive', 'archive_sha256': 'unrelated-archive',
                   'completed': False, 'outer_labels_opened': True}
        for filename in ('result.json', 'prediction_freeze.json'):
            for field, value in invalid.items():
                with self.subTest(file=filename, field=field):
                    directory = self.origin()
                    path = directory / filename
                    data = json.loads(path.read_text())
                    data[field] = value
                    write_json(path, data)
                    with patch('numpy.load') as labels, self.assertRaises(ValueError):
                        followup.origin_receipt(self.protocol_path, self.protocol, 'one', 'offline')
                    labels.assert_not_called()

    def test_completion_and_label_flags_must_be_literal_booleans(self):
        for filename in ('result.json', 'prediction_freeze.json'):
            for field, value in [('completed', 1), ('outer_labels_opened', 0)]:
                with self.subTest(file=filename, field=field):
                    directory = self.origin()
                    path = directory / filename
                    data = json.loads(path.read_text())
                    data[field] = value
                    write_json(path, data)
                    with self.assertRaises(ValueError):
                        followup.origin_receipt(self.protocol_path, self.protocol, 'one', 'offline')

    def test_previous_offline_requires_previous_archive_identity(self):
        directory = self.origin(mode='previous_offline')
        origin = followup.origin_receipt(self.protocol_path, self.protocol, 'one', 'previous_offline')
        self.assertEqual(origin['result']['archive_sha256'], 'previous-archive')
        for filename in ('result.json', 'prediction_freeze.json'):
            path = directory / filename
            data = json.loads(path.read_text())
            data['archive_sha256'] = self.protocol['archive_sha256']
            write_json(path, data)
        with self.assertRaises(ValueError):
            followup.origin_receipt(self.protocol_path, self.protocol, 'one', 'previous_offline')

    def test_missing_result_or_receipt_cannot_count_as_completed(self):
        for filename in ('result.json', 'prediction_freeze.json'):
            with self.subTest(file=filename):
                directory = self.origin()
                (directory / filename).unlink()
                with self.assertRaises((ValueError, FileNotFoundError)):
                    followup.origin_receipt(self.protocol_path, self.protocol, 'one', 'offline')

    def test_result_and_receipt_prediction_hashes_must_agree(self):
        directory = self.origin(passed=True, prediction=True)
        path = directory / 'prediction_freeze.json'
        receipt = json.loads(path.read_text())
        receipt['submission_sha256'] = 'different-csv'
        write_json(path, receipt)
        with self.assertRaises(ValueError):
            followup.origin_receipt(self.protocol_path, self.protocol, 'one', 'offline')

    def test_changed_or_deleted_prediction_invalidates_even_failed_run(self):
        for passed in (False, True):
            for delete in (False, True):
                with self.subTest(passed=passed, delete=delete):
                    directory = self.origin(passed=passed, prediction=True)
                    path = directory / 'task/submission.csv'
                    if delete:
                        path.unlink()
                    else:
                        path.write_text('row_id,target\na,999\nb,999\n')
                    with self.assertRaises(ValueError):
                        followup.origin_receipt(self.protocol_path, self.protocol, 'one', 'offline')

    def test_unhashed_prediction_is_rejected_even_for_failed_run(self):
        directory = self.origin()
        prediction = directory / 'task/submission.csv'
        prediction.parent.mkdir()
        prediction.write_text('row_id,target\na,1\n')
        with self.assertRaises(ValueError):
            followup.origin_receipt(self.protocol_path, self.protocol, 'one', 'offline')

    def test_passed_run_requires_prediction_and_hash(self):
        self.origin(passed=True)
        with self.assertRaises(ValueError):
            followup.origin_receipt(self.protocol_path, self.protocol, 'one', 'offline')


class EvaluationBarrierTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.path = self.root / 'continuation.json'
        write_json(self.path, {})
        self.sidecar, self.new, self.old = {}, {'cases': {}}, {'cases': {}}

    def test_invalid_continuation_blocks_before_completion_scan_or_label_load(self):
        with (patch.object(followup, 'verify', side_effect=ValueError('changed source')),
              patch.object(followup, 'completed_origins') as completed,
              patch('numpy.load') as labels):
            with self.assertRaisesRegex(ValueError, 'changed source'):
                followup.evaluate(SimpleNamespace(protocol=self.path))
        completed.assert_not_called()
        labels.assert_not_called()
        self.assertFalse((self.root / 'evaluation_started.json').exists())

    def test_incomplete_origin_blocks_before_first_label_load_and_lock(self):
        with (patch.object(followup, 'verify', return_value=(self.sidecar, self.new, self.old)),
              patch.object(followup, 'completed_origins', side_effect=ValueError('sixth origin missing')) as completed,
              patch('numpy.load') as labels):
            with self.assertRaisesRegex(ValueError, 'sixth origin missing'):
                followup.evaluate(SimpleNamespace(protocol=self.path))
        completed.assert_called_once_with(self.path, self.sidecar, self.new, self.old)
        labels.assert_not_called()
        self.assertFalse((self.root / 'evaluation_started.json').exists())

    def test_crashed_evaluation_lock_blocks_all_future_label_access(self):
        lock = self.root / 'evaluation_started.json'
        lock.write_text('{"previous_attempt": true}\n')
        before = lock.read_bytes()
        with (patch.object(followup, 'verify', return_value=(self.sidecar, self.new, self.old)),
              patch.object(followup, 'completed_origins', return_value={}),
              patch('numpy.load') as labels):
            with self.assertRaises(FileExistsError):
                followup.evaluate(SimpleNamespace(protocol=self.path))
        labels.assert_not_called()
        self.assertEqual(lock.read_bytes(), before)


class ContinuationOriginTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)

    def continuation(self, *, archive_changed=False):
        old_path = self.root / 'original/protocol.json'
        new_path = self.root / 'continuation/protocol.json'
        old = {'cases': {'one': {}, 'two': {}}, 'archive': '/unused/current.zip',
               'previous_archive': '/unused/previous.zip', 'archive_sha256': 'current-archive',
               'previous_archive_sha256': 'previous-archive', 'provider': {'model': 'original'},
               'budget_seconds': 600, 'seed': 42}
        new = copy.deepcopy(old)
        new.update(provider={'model': 'followup'}, continuation_from_protocol=str(old_path),
                   provider_identity_changed=True, created_utc='2026-10-21T00:00:00+00:00')
        if archive_changed:
            new.update(archive='/unused/new.zip', archive_sha256='new-archive')
        write_json(old_path, old)
        write_json(new_path, new)
        origins = []
        for case in old['cases']:
            for mode in followup.runner.MODES:
                reused = mode == 'previous_offline' or (mode == 'offline' and not archive_changed)
                protocol_path, protocol = (old_path, old) if reused else (new_path, new)
                directory = protocol_path.parent / 'runs' / mode / case
                receipt = {'completed': True, 'protocol_sha256': sha256(protocol_path),
                           'case': case, 'mode': mode, 'outer_labels_opened': False,
                           'archive_sha256': protocol['previous_archive_sha256' if mode == 'previous_offline'
                                                      else 'archive_sha256'], 'submission_sha256': None}
                write_json(directory / 'prediction_freeze.json', receipt)
                write_json(directory / 'result.json', {**receipt, 'passed_pre_outer': False,
                           'wall_seconds': 0, 'report': {}, 'llm_audit': {'passed': False}})
                origin = {'case': case, 'mode': mode, 'protocol_path': str(protocol_path),
                          'protocol_sha256': sha256(protocol_path),
                          'kind': 'reused_original_control' if reused else 'new_' + mode + '_run'}
                if reused:
                    actual = followup.origin_receipt(protocol_path, protocol, case, mode)
                    origin.update({k: v for k, v in actual.items() if k not in {'result', 'receipt'}})
                origins.append(origin)
        sidecar = {'origins': origins, 'previous_protocol': str(old_path), 'new_protocol': str(new_path),
                   'previous_protocol_sha256': sha256(old_path), 'new_protocol_sha256': sha256(new_path),
                   'previous_provider': old['provider'], 'new_provider': new['provider'],
                   'source_and_inputs_changed': archive_changed}
        path = new_path.parent / 'continuation.json'
        write_json(path, sidecar)
        return path, sidecar, new, old

    def test_both_continuations_keep_six_distinct_original_identities(self):
        for archive_changed in (False, True):
            with self.subTest(archive_changed=archive_changed):
                path, sidecar, new, old = self.continuation(archive_changed=archive_changed)
                with patch('numpy.load') as labels:
                    completed = followup.completed_origins(path, sidecar, new, old)
                labels.assert_not_called()
                self.assertEqual(set(completed), {(case, mode) for case in old['cases']
                                                  for mode in followup.runner.MODES})
                reused = 0
                for origin in sidecar['origins']:
                    record = completed[(origin['case'], origin['mode'])]
                    self.assertEqual(record['result']['protocol_sha256'], origin['protocol_sha256'])
                    self.assertEqual(record['receipt']['protocol_sha256'], origin['protocol_sha256'])
                    self.assertEqual(record['origin']['protocol_path'], origin['protocol_path'])
                    if origin['kind'] == 'reused_original_control':
                        reused += 1
                        self.assertTrue(Path(record['result_path']).is_relative_to(self.root / 'original'))
                self.assertEqual(reused, 2 if archive_changed else 4)

    def test_reused_control_metadata_cannot_be_rewritten_after_freeze(self):
        for artifact in ('result_path', 'receipt_path'):
            with self.subTest(artifact=artifact):
                path, sidecar, new, old = self.continuation()
                origin = next(item for item in sidecar['origins'] if item['kind'] == 'reused_original_control')
                source = Path(origin[artifact])
                data = json.loads(source.read_text())
                data['completed_utc'] = 'rewritten-after-freeze'
                write_json(source, data)
                with patch('numpy.load') as labels, self.assertRaises(ValueError):
                    followup.completed_origins(path, sidecar, new, old)
                labels.assert_not_called()

    def test_reused_control_origin_paths_cannot_point_to_copied_results(self):
        for field in ('result_path', 'receipt_path', 'prediction_path'):
            with self.subTest(field=field):
                path, sidecar, new, old = self.continuation()
                sidecar['origins'][0][field] = str(self.root / 'copied-artifact')
                with self.assertRaises(ValueError):
                    followup.completed_origins(path, sidecar, new, old)

    def test_each_missing_new_completion_blocks_actual_barrier_before_labels(self):
        for archive_changed, mode in ((False, 'adaptive'), (True, 'offline'), (True, 'adaptive')):
            for filename in ('result.json', 'prediction_freeze.json'):
                with self.subTest(archive_changed=archive_changed, mode=mode, filename=filename):
                    path, sidecar, new, old = self.continuation(archive_changed=archive_changed)
                    (path.parent / 'runs' / mode / 'two' / filename).unlink()
                    with (patch.object(followup, 'verify', return_value=(sidecar, new, old)),
                          patch('numpy.load') as labels):
                        with self.assertRaises((ValueError, FileNotFoundError)):
                            followup.evaluate(SimpleNamespace(protocol=path))
                    labels.assert_not_called()
                    self.assertFalse((path.parent / 'evaluation_started.json').exists())

    def test_incomplete_origin_list_does_not_satisfy_six_run_barrier(self):
        path, sidecar, new, old = self.continuation()
        sidecar['origins'].pop()
        with self.assertRaises(ValueError):
            followup.completed_origins(path, sidecar, new, old)

    def test_provider_and_continuation_annotations_are_permitted(self):
        _, _, new, old = self.continuation()
        self.assertTrue(followup.controlled_protocol(old, new))

    def test_frozen_case_settings_seed_and_previous_archive_cannot_change(self):
        _, _, new, old = self.continuation()
        for field, value in [('seed', 99), ('budget_seconds', 601),
                             ('previous_archive_sha256', 'replacement'),
                             ('cases', {'one': {'metadata': {'split': 'different'}}, 'two': {}})]:
            with self.subTest(field=field):
                changed = copy.deepcopy(new)
                changed[field] = value
                self.assertFalse(followup.controlled_protocol(old, changed))

    def test_current_archive_change_requires_exact_explicit_override(self):
        _, _, new, old = self.continuation(archive_changed=True)
        override = {key: new[key] for key in ('archive', 'archive_sha256')}
        self.assertFalse(followup.controlled_protocol(old, new))
        self.assertTrue(followup.controlled_protocol(old, new, override))
        for field, value in [('archive_sha256', 'unapproved-archive'), ('seed', 99),
                             ('previous_archive_sha256', 'replacement')]:
            with self.subTest(field=field):
                changed = copy.deepcopy(new)
                changed[field] = value
                self.assertFalse(followup.controlled_protocol(old, changed, override))

    def test_exclusive_evaluation_lock_exists_before_first_label_load(self):
        class StopBeforeReadingLabels(BaseException):
            pass

        path, sidecar, new, old = self.continuation()
        for case, info in new['cases'].items():
            info.update(metadata={'metric': 'rmse'}, path=str(self.root / case),
                        evaluator_path=str(self.root / case / 'sealed-labels.npz'))
        new['case_evaluation_scope'] = {case: 'diagnostic' for case in new['cases']}

        def before_label_load(*args, **kwargs):
            self.assertEqual(kwargs, {'allow_pickle': False})
            lock = json.loads((path.parent / 'evaluation_started.json').read_text())
            self.assertIs(lock['all_six_origin_receipts_verified'], True)
            self.assertEqual(lock['continuation_sha256'], sha256(path))
            raise StopBeforeReadingLabels()

        with (patch.object(followup, 'verify', return_value=(sidecar, new, old)),
              patch('pandas.read_csv'), patch('numpy.load', side_effect=before_label_load) as labels):
            with self.assertRaises(StopBeforeReadingLabels):
                followup.evaluate(SimpleNamespace(protocol=path))
        labels.assert_called_once()
        self.assertFalse((path.parent / 'comparison.json').exists())


if __name__ == '__main__':
    unittest.main()
