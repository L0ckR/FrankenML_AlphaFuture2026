import copy
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

import audit_v28_integrity as audit


class BoundedProseTests(unittest.TestCase):
    def fixture(self):
        action = {'tool': 'propose_blend', 'member_ids': ['t1', 't2'],
            'weights': [0.25, 0.75], 'weight_mode': 'oof', 'folds': 3,
            'reason': 'Результаты: ' + 'evidence ' * 40,
            'evidence_claims': [{'fact_id': 't1:status', 'value': 'ok'}],
            'evidence_audit': {'call': 1, 'request_sha256': 'a' * 64}}
        result = {'trial_id': 'research_0', 'tool': action['tool'], 'action': action}
        visible = copy.deepcopy(result); visible['action']['reason'] = action['reason'][:240]
        payload = {'research_results': [visible], 'observed_facts': []}
        sha = hashlib.sha256(json.dumps(payload, ensure_ascii=False).encode()).hexdigest()
        events = [{'event': 'request', 'call': 2, 'request_sha256': 'b' * 64,
            'payload_sha256': sha, 'evidence_summary': {'research_result_evidence': [copy.deepcopy(visible)]}},
            {'event': 'request_context', 'call': 2, 'payload_sha256': sha, 'payload': payload}]
        raw = {'passed': False, 'errors': [{'reason': 'visible_result_identity_mismatch',
            'call': 2, 'trial_id': 'research_0', 'field': 'action'}]}
        return raw, events, [result]

    def test_known_prose_only_accepted_preserving_raw(self):
        raw, events, results = self.fixture(); previous = copy.deepcopy((raw, events, results))
        out = audit.supplement_research_audit(raw, events, results)
        self.assertTrue(out['passed']); self.assertEqual(out['errors'], [])
        self.assertEqual(out['raw_before_bounded_prose_supplement'], raw)
        self.assertEqual((raw, events, results), previous)
        self.assertTrue(out['bounded_prose_supplement']['proofs'][0]['execution_and_claim_fields_exact'])

    def reseal(self, events):
        payload = events[1]['payload']
        events[0]['evidence_summary']['research_result_evidence'] = copy.deepcopy(payload['research_results'])
        sha = hashlib.sha256(json.dumps(payload, ensure_ascii=False).encode()).hexdigest()
        events[0]['payload_sha256'] = events[1]['payload_sha256'] = sha

    def test_execution_or_claim_tamper_never_waived(self):
        for field, value in [('tool', 'propose_stack'), ('member_ids', ['t2', 't1']),
            ('weights', [0.250000000001, 0.75]), ('folds', True), ('weight_mode', 'fixed'),
            ('evidence_claims', [{'fact_id': 't1:status', 'value': 'failed'}]),
            ('evidence_audit', {'call': 999}), ('unknown_execution_option', True)]:
            with self.subTest(field=field):
                raw, events, results = self.fixture()
                events[1]['payload']['research_results'][0]['action'][field] = value
                self.reseal(events)
                out = audit.supplement_research_audit(raw, events, results)
                self.assertFalse(out['passed']); self.assertEqual(out['errors'], raw['errors'])

    def test_shorter_longer_changed_or_missing_reason_rejected(self):
        for operation in ['short', 'long', 'changed', 'missing']:
            raw, events, results = self.fixture(); a = events[1]['payload']['research_results'][0]['action']
            if operation == 'short': a['reason'] = a['reason'][:239]
            if operation == 'long': a['reason'] += 'x'
            if operation == 'changed': a['reason'] = 'X' + a['reason'][1:]
            if operation == 'missing': a.pop('reason')
            self.reseal(events)
            self.assertFalse(audit.supplement_research_audit(raw, events, results)['passed'])

    def test_payload_tamper_and_summary_disagreement_rejected(self):
        raw, events, results = self.fixture(); events[1]['payload']['extra'] = 1
        self.assertFalse(audit.supplement_research_audit(raw, events, results)['passed'])
        raw, events, results = self.fixture()
        events[0]['evidence_summary']['research_result_evidence'][0]['action']['weights'] = [0.5, 0.5]
        self.assertFalse(audit.supplement_research_audit(raw, events, results)['passed'])

    def test_duplicate_identity_or_missing_context_rejected(self):
        for kind in ['result', 'request', 'context', 'missing_context']:
            raw, events, results = self.fixture()
            if kind == 'result': results.append(copy.deepcopy(results[0]))
            if kind == 'request': events.append(copy.deepcopy(events[0]))
            if kind == 'context': events.append(copy.deepcopy(events[1]))
            if kind == 'missing_context': events.pop()
            self.assertFalse(audit.supplement_research_audit(raw, events, results)['passed'])

    def test_unrelated_errors_retained(self):
        raw, events, results = self.fixture()
        other = {'reason': 'secondary_fit_provenance_mismatch', 'trial_id': 'research_0'}
        raw['errors'].append(other)
        out = audit.supplement_research_audit(raw, events, results)
        self.assertFalse(out['passed']); self.assertEqual(out['errors'], [other])

    def test_false_without_error_is_not_repaired(self):
        raw, events, results = self.fixture(); raw['errors'] = []
        self.assertFalse(audit.supplement_research_audit(raw, events, results)['passed'])

    def test_extra_error_fields_and_nonfinite_fail_closed(self):
        raw, events, results = self.fixture(); raw['errors'][0]['unrecognized'] = True
        self.assertFalse(audit.supplement_research_audit(raw, events, results)['passed'])
        raw, events, results = self.fixture(); results[0]['action']['weights'][0] = float('nan')
        self.assertFalse(audit.supplement_research_audit(raw, events, results)['passed'])

    def test_wrapper_preserves_other_gates_and_reads_only_json(self):
        raw, events, results = self.fixture()
        with tempfile.TemporaryDirectory() as folder:
            p = Path(folder)
            (p/'llm_events.jsonl').write_text('\n'.join(json.dumps(e, ensure_ascii=False) for e in events))
            (p/'research_results.json').write_text(json.dumps(results, ensure_ascii=False))
            frozen = {'research_audit': raw, 'checks': {'research_evidence_integrity': False,
                'llm_evidence_integrity': False}, 'llm_audit': {'passed': False}}
            out = audit.supplement_frozen_audit(frozen, p)
            self.assertTrue(out['checks']['research_evidence_integrity'])
            self.assertFalse(out['checks']['llm_evidence_integrity'])
            self.assertFalse(out['llm_audit']['passed']); self.assertFalse(frozen['research_audit']['passed'])


if __name__ == '__main__':
    unittest.main()
