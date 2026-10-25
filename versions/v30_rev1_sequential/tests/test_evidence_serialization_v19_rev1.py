"""Synthetic in-memory diagnostics through real Planner; no fits or live API."""
import copy
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / 'src'
if not SOURCE.exists():
    SOURCE = ROOT.parent / '.local_setup/v19_revision_candidate/src'
sys.path.insert(0, str(SOURCE))

import numpy as np
from frankenml_evidence_memory import canonical_json, research_memory_archive, sha256
from frankenml_journal import atomic_json, json_default
from frankenml_llm import Planner
from frankenml_metrics import metric_summary


def classification_record():
    diagnostics = metric_summary(np.array([0, 1, 1, 0]),
        np.array([[.8, .2], [.8, .2], [.2, .8], [.2, .8]]),
        'classification', 'macro_f1', classes=['a', 'b'])
    return {'trial_id': 'synthetic', 'status': 'ok', 'origin': 'builtin',
        'score': diagnostics['score'], 'utility': diagnostics['score'],
        'candidate': {'family': 'linear', 'params': {}, 'features': {}},
        'metadata': {'numpy_count': np.int64(4), 'numpy_float': np.float32(.125)},
        'diagnostics': diagnostics, 'split_hash': 'synthetic_split'}


class EvidenceSerializationTests(unittest.TestCase):
    def test_classification_producer_returns_native_confusion_indices(self):
        summary = classification_record()['diagnostics']
        self.assertTrue(summary['largest_confusions'])
        for row in summary['largest_confusions']:
            self.assertTrue(all(type(row[k]) is int for k in ('true_class_index', 'predicted_class_index', 'count')))
        json.dumps(summary, allow_nan=False)

    def test_raw_numpy_values_and_journal_roundtrip_have_identical_archive_hashes(self):
        record = classification_record()
        record['metadata'].update(array=np.array([[1, 2], [3, 4]], dtype=np.int64),
            boolean=np.bool_(True), path=Path('synthetic/path'))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'record.json'
            atomic_json(path, record)
            normalized = json.loads(path.read_text())
        raw_archive = research_memory_archive([record], [])
        saved_archive = research_memory_archive([normalized], [])
        self.assertEqual(raw_archive, saved_archive)
        self.assertEqual(sha256(raw_archive), sha256(saved_archive))
        self.assertEqual(canonical_json(record), canonical_json(normalized))
        self.assertIsInstance(record['metadata']['numpy_count'], np.integer)

    def test_existing_plain_python_bytes_are_stable_and_order_is_deterministic(self):
        value = {'z': [None, False, 1, 1.0, '1'], 'a': {'x': -.25, 'label': 'тест'}}
        before = json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(',', ':'), allow_nan=False)
        self.assertEqual(canonical_json(value), before)
        self.assertEqual(sha256(value), hashlib.sha256(before.encode()).hexdigest())
        self.assertEqual(sha256(value), sha256({'a': value['a'], 'z': value['z']}))

    def test_numeric_boolean_and_string_types_remain_distinct(self):
        self.assertEqual(canonical_json(np.int64(1)), canonical_json(1))
        self.assertEqual(canonical_json(np.bool_(True)), canonical_json(True))
        for typ in (np.float16, np.float32, np.float64):
            value = typ(.125)
            self.assertEqual(canonical_json(value), canonical_json(value.item()))
        self.assertEqual(len({sha256(v) for v in (True, 1, 1.0, '1')}), 4)

    def test_nonfinite_values_are_rejected_without_stringification(self):
        for typ in (float, np.float16, np.float32, np.float64):
            for number in (float('nan'), float('inf'), -float('inf')):
                with self.subTest(typ=typ, value=str(number)):
                    with self.assertRaises(ValueError): canonical_json({'value': typ(number)})
                    with self.assertRaises(ValueError): canonical_json(np.array([typ(number)]))
                    record = classification_record(); record['metadata']['invalid'] = typ(number)
                    with self.assertRaises(ValueError): research_memory_archive([record], [])

    def test_unknown_objects_and_complex_values_raise_not_repr(self):
        for value in (object(), complex(1, 2), np.complex128(1 + 2j)):
            with self.subTest(typ=type(value).__name__):
                with self.assertRaises(TypeError): canonical_json({'value': value})

    def test_real_planner_requests_from_raw_diagnostics_and_persisted_memory_both_toolkit_flags(self):
        for toolkit in ('0', '1'):
            with self.subTest(toolkit=toolkit), tempfile.TemporaryDirectory() as directory:
                captured = []

                async def provider_stub(planner, body, timeout_seconds):
                    captured.append(copy.deepcopy(body))
                    return {'choices': [{'message': {'content': '{"candidates": []}'}, 'finish_reason': 'stop'}],
                        'usage': {'prompt_tokens': 12, 'completion_tokens': 8}, 'model': 'synthetic-local'}

                environment = {'OPENAI_API_KEY': 'synthetic-local-key', 'OPENAI_MODEL': 'synthetic-local',
                    'OPENAI_BASE_URL': 'https://synthetic.invalid/v1', 'FRANKEN_LLM_TOOLKIT': toolkit,
                    'FRANKEN_LLM_CONTEXT_CHARS': '18000'}
                record = classification_record()
                # Keep raw NumPy values in the successful record, as Engine
                # does after regenerating diagnostics outside the worker JSON.
                with patch.dict(os.environ, environment, clear=True), patch.object(Planner, '_sdk_chat', provider_stub):
                    planner = Planner({'task_type': 'classification', 'metric': 'macro_f1'}, Path(directory),
                                      time.monotonic() + 60, loop='adaptive')
                    self.assertEqual(planner.propose({}, [record], [record], 30), [])
                self.assertEqual(len(captured), 1)
                self.assertEqual(planner.http_successful_calls, 1)  # stub transport, no network
                payload = json.loads(captured[0]['messages'][-1]['content'])
                self.assertTrue(payload['observed_facts'])
                scores = [fact for fact in payload['observed_facts'] if fact['fact_id'] == 'synthetic:score']
                self.assertEqual(len(scores), 1)
                self.assertIs(type(scores[0]['value']), float)
                self.assertEqual(scores[0]['value'], record['score'])
                diagnostic = next(row['diagnostics'] for row in payload['evidence'] if row['trial_id'] == 'synthetic')
                self.assertIs(type(diagnostic['n_rows']), int)
                self.assertEqual(diagnostic['n_rows'], 4)
                archives = list(Path(directory).glob('research_memory_*.json'))
                if toolkit == '1':
                    self.assertEqual(len(archives), 1)
                    memory = payload['research_memory']
                    saved = json.loads(archives[0].read_text())
                    roundtrip = json.loads(json.dumps(record, default=json_default, allow_nan=False))
                    self.assertEqual(saved, research_memory_archive([record], []))
                    self.assertEqual(saved, research_memory_archive([roundtrip], []))
                    self.assertEqual(memory['archive_sha256'], sha256(saved))
                    self.assertTrue(memory['archive_persisted'])
                else:
                    self.assertEqual(archives, [])
                    self.assertNotIn('research_memory', payload)

    def test_invalid_memory_record_still_fails_before_mock_provider(self):
        for invalid, exception in ((object(), TypeError), (np.float32('nan'), ValueError),
                                   (np.float64('inf'), ValueError)):
            with self.subTest(kind=type(invalid).__name__), tempfile.TemporaryDirectory() as directory:
                record = classification_record(); record['metadata']['invalid'] = invalid
                environment = {'OPENAI_API_KEY': 'synthetic-local-key', 'OPENAI_MODEL': 'synthetic-local',
                    'OPENAI_BASE_URL': 'https://synthetic.invalid/v1', 'FRANKEN_LLM_TOOLKIT': '1'}
                with patch.dict(os.environ, environment, clear=True), patch.object(Planner, '_sdk_chat') as provider:
                    planner = Planner({'task_type': 'classification', 'metric': 'macro_f1'}, Path(directory),
                                      time.monotonic() + 60, loop='adaptive')
                    with self.assertRaises(exception): planner.propose({}, [record], [record], 30)
                    provider.assert_not_called()


if __name__ == '__main__':
    unittest.main()
