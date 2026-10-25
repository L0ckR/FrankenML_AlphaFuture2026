"""Offline actual-SDK mock transport regression suite for the extracted V41 ZIP."""
import argparse
import copy
import hashlib
import importlib.util
import io
import json
import os
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

p = argparse.ArgumentParser()
p.add_argument('--source', type=Path, required=True)
p.add_argument('--output', type=Path, required=True)
args = p.parse_args()
source = args.source.resolve()
os.environ['FRANKEN_TEST_TRANSPORT_SRC'] = str(source)
sys.path.insert(0, str(source))
historical = Path('versions/v37_structured_transport/tests/test_structured_transport.py')
spec = importlib.util.spec_from_file_location('v41_prior_transport_contracts', historical)
base = importlib.util.module_from_spec(spec)
spec.loader.exec_module(base)


class FastPolicy(base.StructuredTransportTests):
    def test_default_is_fast_only_for_known_routes(self):
        for route in (base.BASE, 'https://opencode.ai/zen/go/v1', 'https://api.xiaomimimo.com/v1'):
            body = base.native_body(base=route)
            self.assertEqual(body['thinking'], {'type': 'disabled'})
            self.assertEqual(body['response_format'], {'type': 'json_object'})
            self.assertNotIn('reasoning_effort', body)
            self.assertNotIn('thinking', base.native_body('json_mode', base=route))
        self.assertEqual(base.providers.resolve_wire_policy(base.BASE, base.MODEL), 'fast_json')

    def test_retry_keeps_fixed_fast_policy_and_exact_facts(self):
        planner = self.planner()
        bodies = []
        async def exchange(body, timeout):
            bodies.append(copy.deepcopy(body))
            return base.response('{"candidates":' if len(bodies) == 1 else '{"candidates":[]}')
        payload = {'observed_facts': [{'fact_id': 'trial:score', 'value': 30.05475321335378}]}
        with patch.object(planner, '_sdk_chat', side_effect=exchange):
            self.assertEqual(planner._chat('planner', payload), {'candidates': []})
        self.assertEqual(len(bodies), 2)
        for body in bodies:
            self.assertEqual(body['thinking'], {'type': 'disabled'})
            delivered, _ = json.JSONDecoder().raw_decode(body['messages'][1]['content'])
            self.assertEqual(delivered['observed_facts'], payload['observed_facts'])
        requests = [row for row in self.events(planner) if row['event'] == 'request']
        self.assertEqual(requests[0]['role_deadline_monotonic'], requests[1]['role_deadline_monotonic'])
        self.assertTrue(all(row['wire_policy_effective'] == 'fast_json' for row in requests))


selected = [
    'test_auto_unknown_routes_models_and_url_injection_keep_baseline',
    'test_explicit_unsupported_policy_fails_before_network',
    'test_summary_flags_match_actual_request_for_each_policy_and_unknown_provider',
    'test_sdk_boundary_rejects_nested_or_invalid_thinking_without_mutation',
    'test_actual_sdk_http_body_matches_hashed_native_body_for_all_policies',
    'test_actual_sdk_total_deadline_remains_bounded_without_retries',
    'test_native_digest_mismatch_is_rejected_before_sdk_construction',
    'test_recorded_invalid_json_and_duplicate_key_remain_rejected',
    'test_baseline_policy_remains_baseline_after_invalid_json',
    'test_recorded_timeouts_do_not_trigger_inline_retry_or_weaken_accounting',
    'test_complete_json_does_not_make_bad_citations_valid',
    'test_complete_fences_remain_supported_but_prose_nonfinite_and_duplicate_fail',
]
suite = unittest.TestSuite([base.StructuredTransportTests(name) for name in selected] +
    [FastPolicy('test_default_is_fast_only_for_known_routes'),
     FastPolicy('test_retry_keeps_fixed_fast_policy_and_exact_facts')])
stream = io.StringIO()
result = unittest.TextTestRunner(stream=stream, verbosity=2).run(suite)
out = args.output.resolve()
out.mkdir(parents=True, exist_ok=False)
(out / 'tests.log').write_text(stream.getvalue())
sha = lambda path: hashlib.sha256(Path(path).read_bytes()).hexdigest()
rec = lambda path: {'path': str(Path(path).resolve()), 'sha256': sha(path)}
for name, module in sys.modules.items():
    if name.startswith('frankenml_') and getattr(module, '__file__', None):
        assert Path(module.__file__).resolve().parent == source
report = {'schema': 'v41_exact_transport_regression_v1', 'status': 'PASS' if result.wasSuccessful() else 'FAIL',
    'tests_run': result.testsRun, 'failures': len(result.failures), 'errors': len(result.errors),
    'source_sha256': {path.name: sha(path) for path in sorted(source.glob('*.py'))},
    'evidence_files': [rec(__file__), rec(historical), rec(out / 'tests.log')],
    'real_api_calls': 0, 'actual_sdk_http_mock_only': True, 'model_fits': 0, 'external_data_read': False}
(out / 'summary.json').write_text(json.dumps(report, indent=2) + '\n')
print(json.dumps({'status': report['status'], 'summary': rec(out / 'summary.json')}))
raise SystemExit(not result.wasSuccessful())
