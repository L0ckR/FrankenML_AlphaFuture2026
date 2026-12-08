"""Independent empty-envelope adversarial audit; no API, constructors or fits."""
import ast, copy, hashlib, importlib.util, json, math, tempfile, unittest
from pathlib import Path
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module
F = load('empty_decision_cleaning_fixture', HERE / 'test_inherited_cleaning_auditor.py')
I = load('empty_decision_atomic_fixture', HERE / 'test_inactive_slot.py')
A = F.audit
OLD = load('frozen_rev16_empty_audit', ROOT / 'scripts/audit_v41_rev16_tools.py')
EMPTY = {'candidates': None, 'research_actions': None}
CANONICAL = {'candidates': [], 'research_actions': []}
def digest(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
        separators=(',', ':'), allow_nan=False).encode()).hexdigest()

class EmptyDecisionAuditTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.context = A.consumer_module().archive_modules(A.ARCHIVE_PATH, A.ARCHIVE_SHA256['v41'])
        _, cls.planner = cls.context.__enter__()
    @classmethod
    def tearDownClass(cls):
        cls.context.__exit__(None, None, None)
    def setUp(self):
        self.network = patch('socket.socket', side_effect=AssertionError('network forbidden'))
        self.network.start(); self.addCleanup(self.network.stop)
    def events(self, raw=None):
        fixture = I.InactiveSlotAuditTests(methodName='runTest')
        fixture.planner = self.planner
        return fixture.events(copy.deepcopy(EMPTY if raw is None else raw), budget=0)
    def private_fixture(self):
        fixture = F.CleaningAuditorTests(methodName='runTest')
        fixture.setUp(); self.addCleanup(fixture.doCleanups)
        events = copy.deepcopy(fixture.events)
        audit = copy.deepcopy(fixture.accepted['evidence_audit'])
        response = next(e for e in events if e.get('event') == 'response' and e.get('call') == audit['call'])
        response['response'] = json.dumps(EMPTY)
        response['planner_envelope'] = A.singleton_envelope_receipt(EMPTY)
        return fixture, events, audit, response
    def test_exact_two_null_only_has_new_receipt_in_both_root_orders(self):
        for raw in (EMPTY, dict(reversed(list(EMPTY.items())))):
            before = copy.deepcopy(raw)
            self.assertEqual(A.canonical_planner_envelope(raw), CANONICAL)
            self.assertEqual(self.planner.validate_planner_envelope(raw), ([], []))
            receipt = A.singleton_envelope_receipt(raw)
            self.assertEqual(receipt, self.planner.planner_envelope_receipt(raw))
            self.assertEqual(receipt, {'schema_version': 3,
                'rule': 'two_inactive_roots_to_empty_decision_v1',
                'raw_envelope_sha256': digest(raw), 'canonical_envelope_sha256': digest(CANONICAL),
                'operations': [{'path': key, 'rule': 'explicit_null_no_action_to_empty_array_v1',
                    'source_value_sha256': digest(None), 'target_value_sha256': digest([])} for key in raw]})
            self.assertEqual(raw, before)
            self.assertTrue(A.atomic_planner_request_audit(self.events(raw), self.planner)['passed'])
    def test_legacy_v1_v2_receipts_stay_exact_and_two_null_old_failure_is_preserved(self):
        active = {'family': 'lightgbm', 'params': {}}
        for raw in ({'candidates': []}, CANONICAL, {'research_actions': []},
                    {'candidates': active}, {'candidates': [active]},
                    {'candidates': active, 'research_actions': None},
                    {'candidates': None, 'research_actions': [active]}):
            self.assertEqual(A.singleton_envelope_receipt(raw), OLD.singleton_envelope_receipt(raw))
        with self.assertRaises(ValueError):
            OLD.canonical_planner_envelope(EMPTY)
    def test_partial_malformed_empty_mixed_and_extra_root_shapes_still_fail(self):
        bad = [None, {}, [], {'candidates': None}, {'research_actions': None},
            {'candidates': None, 'research_actions': None, 'reason': 'done'}]
        for value in ([], {}, [None], [{}], False, True, 0, 1, 'null'):
            bad.extend([{'candidates': None, 'research_actions': value},
                        {'candidates': value, 'research_actions': None}])
        for raw in bad:
            with self.subTest(raw=raw):
                with self.assertRaises(ValueError): A.canonical_planner_envelope(raw)
                with self.assertRaises(ValueError): self.planner.validate_planner_envelope(raw)
    def test_every_receipt_field_and_operation_is_bound(self):
        mutations = [lambda r: r.update(schema_version=True), lambda r: r.update(schema_version=2),
            lambda r: r.update(rule='inactive_null_single_decision_v1'),
            lambda r: r.update(raw_envelope_sha256='0'*64),
            lambda r: r.update(canonical_envelope_sha256='0'*64),
            lambda r: r.update(extra='forged'), lambda r: r.update(operations=[]),
            lambda r: r['operations'].pop(), lambda r: r['operations'].reverse(),
            lambda r: r['operations'][0].update(path='params'),
            lambda r: r['operations'][0].update(rule='inactive_null_to_empty_array_v1'),
            lambda r: r['operations'][0].update(source_value_sha256='0'*64),
            lambda r: r['operations'][1].update(target_value_sha256='0'*64)]
        for mutate in mutations:
            events = self.events(); mutate(events[-1]['planner_envelope'])
            self.assertFalse(A.atomic_planner_request_audit(events, self.planner)['passed'])
        for receipt in (None, {}, [], False):
            events = self.events(); events[-1]['planner_envelope'] = receipt
            self.assertFalse(A.atomic_planner_request_audit(events, self.planner)['passed'])
        events = self.events(); events[-1].pop('planner_envelope')
        self.assertFalse(A.atomic_planner_request_audit(events, self.planner)['passed'])
    def test_receipt_cannot_substitute_for_nonempty_or_other_empty_raw_response(self):
        for raw in ({'candidates': []}, CANONICAL, {'candidates': {'family': 'lightgbm'}},
                    {'candidates': None, 'research_actions': {}}):
            events = self.events(); events[-1]['response'] = json.dumps(raw)
            self.assertFalse(A.atomic_planner_request_audit(events, self.planner)['passed'])
    def test_actual_private_consumers_preserve_native_bytes_and_verify_wire(self):
        fixture, events, audit, response = self.private_fixture()
        before = json.dumps(events, sort_keys=True)
        parsed, wire, facts = fixture.modern._wire(audit, events)
        self.assertEqual(parsed, CANONICAL)
        self.assertEqual(wire['planner_envelope'], response['planner_envelope'])
        self.assertEqual(wire['response_text_sha256'], hashlib.sha256(response['response'].encode()).hexdigest())
        _, _, legacy = fixture.tools._readers(A.ARCHIVE_SHA256['v41'])
        self.assertEqual(legacy.decoded_response(response['response']), CANONICAL)
        self.assertEqual(json.dumps(events, sort_keys=True), before)
    def test_private_wire_rejects_changed_receipt_request_facts_and_nonplanner_role(self):
        for kind in ('missing_receipt', 'schema', 'raw_hash', 'target_hash', 'operation', 'request', 'facts', 'role'):
            fixture, events, audit, response = self.private_fixture()
            if kind == 'missing_receipt': response.pop('planner_envelope')
            if kind == 'schema': response['planner_envelope']['schema_version'] = 2
            if kind == 'raw_hash': response['planner_envelope']['raw_envelope_sha256'] = '0'*64
            if kind == 'target_hash': response['planner_envelope']['canonical_envelope_sha256'] = '0'*64
            if kind == 'operation': response['planner_envelope']['operations'][0]['path'] = 'other'
            if kind == 'request': audit['request_sha256'] = '0'*64
            if kind == 'facts': audit['observed_facts_sha256'] = '0'*64
            if kind == 'role':
                for e in events:
                    if e.get('call') == audit['call']: e['purpose'] = 'feature_coder'
            with self.assertRaises((ValueError, KeyError, TypeError)):
                fixture.modern._wire(audit, events)
    def test_empty_reply_cannot_prove_any_accepted_recipe_or_action(self):
        fixture, events, audit, response = self.private_fixture()
        self.assertFalse(fixture.tools._normalization_match(fixture.raw, fixture.accepted,
            fixture.trials, events, fixture.modern))
        _, _, legacy = fixture.tools._readers(A.ARCHIVE_SHA256['v41'])
        action = {'tool': 'inspect_ensemble', 'evidence_audit': audit,
                  'evidence_claims': copy.deepcopy(fixture.accepted.get('evidence_claims', []))}
        with self.assertRaisesRegex(ValueError, 'exact unique provider tool request'):
            legacy._request_proof(action, [e for e in events if e.get('event') == 'request'],
                [e for e in events if e.get('event') == 'request_context'],
                [e for e in events if e.get('event') == 'response'])
    def test_real_private_tool_counts_do_not_count_an_empty_reply_as_training(self):
        fixture, events, audit, response = self.private_fixture()
        events = [e for e in events if e.get('call') == audit['call']]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            for name, value in [('trials.json', []), ('research_results.json', []), ('refits.json', []),
                                ('report.json', {}), ('submission_state.json', {})]:
                (path/name).write_text(json.dumps(value))
            (path/'llm_events.jsonl').write_text('\n'.join(json.dumps(e) for e in events)+'\n')
            (path/'events.jsonl').write_text('')
            result = fixture.modern.audit_run(path)
        counts = result['counts']
        self.assertEqual(counts['successful_provider_responses'], 1)
        for key in ('raw_tabm_proposals', 'verified_accepted_tabm_proposals', 'tabm_primary_attempts',
                    'tabm_primary_neural_trained', 'direct_live_llm_tabm_trials', 'successful_primary_atomic_trials'):
            self.assertEqual(counts[key], 0, key)
        self.assertEqual(counts['verified_tool_actions'], {})
    def test_existing_treatment_gate_still_requires_physical_provenance_and_later_feedback(self):
        path = ROOT/'scripts/run_v26_comparison.py'
        tree = ast.parse(path.read_text())
        nodes = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in ('treatment_audit', 'typed_same')]
        scope = {'math': math}; exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), 'exec'), scope)
        events = self.events(); events[-1]['response_model'] = 'synthetic-offline'
        report = scope['treatment_audit']([], events, {'provider_success_observed': True, 'trained_claim_replay': []})
        self.assertFalse(report['passed'])
        self.assertEqual(report['executed_llm_trial_ids'], [])
        self.assertFalse(report['gates']['executed_provenance_verified_llm_proposal'])
        self.assertFalse(report['gates']['measured_llm_outcome_delivered_to_later_valid_response'])
    def test_historic_fail_and_terminal_latch_are_not_relabelled(self):
        path = ROOT/'experiments/v41_rev11_three_hour_20261025/independent_null_decision_incident_001.json'
        before = path.read_bytes(); incident = json.loads(before)
        self.assertEqual(incident['incident']['response_status'], 'error')
        self.assertEqual(incident['incident']['native_object'], EMPTY)
        self.assertTrue(incident['incident']['request_11_absent'])
        events = self.events(); events[-1].update(status='error', recovery_kind='invalid_response_schema',
            terminal_request_failure={'call': 1, 'purpose': 'planner', 'request_sha256': 'a'*64,
                'category': 'response_schema', 'recovery_kind': 'invalid_response_schema', 'automatic_retry': False})
        result = A.atomic_planner_request_audit(events, self.planner)
        self.assertEqual(result['failed_calls'], [1]); self.assertIsNotNone(result['terminal_failure'])
        events.append({'event': 'request', 'purpose': 'planner', 'call': 2, 'retry': 0, 'request_sha256': 'b'*64})
        self.assertFalse(A.atomic_planner_request_audit(events, self.planner)['passed'])
        self.assertEqual(path.read_bytes(), before)

if __name__ == '__main__': unittest.main(verbosity=2)
