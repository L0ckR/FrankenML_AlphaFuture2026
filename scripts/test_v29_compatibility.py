"""Metadata-only adversarial tests; no agent imports, fits, API or outer labels."""
import copy
import json
from pathlib import Path
import tempfile
import unittest

import audit_v29_compatibility as audit


def fixture():
    trial = {'trial_id': 't_failed', 'status': 'error', 'score': None, 'utility': None,
             'error': 'not a delivered prefix\n' * 30 + ''.join(chr(33 + i % 80) for i in range(240))}
    visible = {k: trial[k] for k in ('trial_id', 'status', 'score', 'utility')}
    visible.update(error=trial['error'][-240:], candidate={'parent_id': 't_parent'})
    payload = {'evidence': [visible]}
    payload_sha = audit.sha_text(json.dumps(payload, ensure_ascii=False))
    request = {'event': 'request', 'call': 2, 'purpose': 'review',
               'payload_sha256': payload_sha, 'message_sha256': payload_sha,
               'request_sha256': 'a' * 64,
               'evidence_summary': {'trial_evidence': [audit._visible_summary(visible)]}}
    context = {'event': 'request_context', 'call': 2, 'purpose': 'review',
               'payload': payload, 'payload_sha256': payload_sha}
    response = {**copy.deepcopy(request), 'event': 'response', 'status': 'ok',
                'response': '{"research_complete":true}', 'response_model': 'actual-provider'}
    error = {'call': 2, 'trial_id': trial['trial_id'], 'reason': 'error_mismatch'}
    gates = {key: key != 'feedback_outcomes_match_trials' for key in audit.REQUIRED_GATES}
    raw = {'passed': False, 'gates': gates, 'feedback_mismatches': [error],
           'trained_claim_replay': [{'trial_id': 't_repaired', 'passed': True}],
           'repair_error_feedback': [], 'execution_failure_feedback_trial_ids': []}
    return raw, [request, context, response], [trial]


def bind_payload(events):
    request, context, response = events[:3]
    payload_sha = audit.sha_text(json.dumps(context['payload'], ensure_ascii=False))
    context['payload_sha256'] = payload_sha
    request['payload_sha256'] = request['message_sha256'] = payload_sha
    row = audit._visible_record(context['payload'], 't_failed')
    request['evidence_summary'] = {'trial_evidence': [audit._visible_summary(row)]}
    for key in ('payload_sha256', 'message_sha256', 'evidence_summary'):
        response[key] = copy.deepcopy(request[key])


class ErrorTailCompatibilityTests(unittest.TestCase):
    def test_known_v22_alias_and_missing_repairs_remain_distinct(self):
        base = Path(__file__).resolve().parents[1] / 'experiments/v28_hourly_20261023/comparison_hourly/runs/v22'
        if not base.is_dir():
            self.skipTest('Historical metadata fixture unavailable')
        for name, applied in (('original_classification_shift', True), ('original_regression', False)):
            with self.subTest(case=name):
                directory = base / name
                raw = json.loads((directory / 'evidence.json').read_text())
                works = list((directory / 'task/frankenml_runs').iterdir())
                self.assertEqual(len(works), 1)
                out = audit.supplement_frozen_audit(raw, works[0], arm='v22')
                self.assertEqual(out['raw_before_v29_compatibility'], raw)
                self.assertEqual(out['v29_compatibility_audit']['applied'], applied)
                self.assertFalse(raw['llm_audit']['passed'])
                self.assertEqual(out['llm_audit']['passed'], applied)
                self.assertEqual(out['llm_audit']['trained_claim_replay'], raw['llm_audit']['trained_claim_replay'])
                self.assertEqual(out['checks']['llm_evidence_integrity'], applied)
                if applied:
                    self.assertEqual(out['v29_compatibility_audit']['removed_exact_errors'],
                        [{'call': 29, 'reason': 'error_mismatch', 'trial_id': 't031_c557437e'}])

    def test_exact_alias_is_proved_without_mutating_inputs(self):
        raw, events, trials = fixture()
        before = copy.deepcopy((raw, events, trials))
        revised, details = audit._supplement_llm_audit(raw, events, trials)
        self.assertTrue(revised['passed'])
        self.assertTrue(details['applied'])
        self.assertEqual(details['proofs'][0]['delivered_error_characters'], 240)
        self.assertEqual(revised['trained_claim_replay'], raw['trained_claim_replay'])
        self.assertEqual(revised['execution_failure_feedback_trial_ids'], [])
        self.assertEqual((raw, events, trials), before)

    def test_other_integrity_failure_and_missing_repair_are_never_healed(self):
        raw, events, trials = fixture()
        raw['gates']['all_trained_fact_citations_match_exact_requests'] = False
        raw['trained_claim_replay'] = [{'trial_id': 't_repair', 'passed': False,
                                      'reason': 'missing_exact_successful_request'}]
        revised, details = audit._supplement_llm_audit(raw, events, trials)
        self.assertTrue(details['applied'])
        self.assertFalse(revised['passed'])
        self.assertEqual(revised['trained_claim_replay'], raw['trained_claim_replay'])

    def test_unexplained_raw_failure_is_preserved(self):
        for mutation in ('unexplained', 'missing_gate', 'nonboolean', 'inconsistent_feedback'):
            with self.subTest(mutation=mutation):
                raw, events, trials = fixture()
                if mutation == 'unexplained':
                    raw['feedback_mismatches'] = []
                    raw['gates']['feedback_outcomes_match_trials'] = True
                elif mutation == 'missing_gate':
                    raw['gates'].pop('request_identity_unique_and_present')
                elif mutation == 'nonboolean':
                    raw['gates']['request_identity_unique_and_present'] = 1
                else:
                    raw['gates']['feedback_outcomes_match_trials'] = True
                revised, details = audit._supplement_llm_audit(raw, events, trials)
                self.assertFalse(details['applied'])
                self.assertEqual(revised, raw)

    def test_every_identity_is_unique(self):
        for duplicate in ('trial', 'request', 'context', 'response', 'request_hash', 'summary'):
            with self.subTest(duplicate=duplicate):
                raw, events, trials = fixture()
                if duplicate == 'trial':
                    trials.append(copy.deepcopy(trials[0]))
                elif duplicate == 'summary':
                    events[0]['evidence_summary']['trial_evidence'] *= 2
                    events[2]['evidence_summary'] = copy.deepcopy(events[0]['evidence_summary'])
                else:
                    row = copy.deepcopy(events[{'request': 0, 'context': 1, 'response': 2,
                                                'request_hash': 0}[duplicate]])
                    if duplicate == 'request_hash':
                        row['call'] = 99
                    events.append(row)
                revised, details = audit._supplement_llm_audit(raw, events, trials)
                self.assertFalse(details['applied'])
                self.assertEqual(revised, raw)

    def test_payload_response_and_summary_hashes_must_bind(self):
        for mutation in ('payload', 'context_hash', 'request_hash', 'response_hash',
                         'response_summary', 'summary_error', 'missing_response', 'failed_response',
                         'empty_model', 'boolean_call', 'context_purpose'):
            with self.subTest(mutation=mutation):
                raw, events, trials = fixture()
                if mutation == 'payload':
                    events[1]['payload']['extra'] = 1
                elif mutation == 'context_hash':
                    events[1]['payload_sha256'] = 'b' * 64
                elif mutation == 'request_hash':
                    events[0]['request_sha256'] = None
                elif mutation == 'response_hash':
                    events[2]['request_sha256'] = 'b' * 64
                elif mutation == 'response_summary':
                    events[2]['evidence_summary']['trial_evidence'][0]['score'] = 3
                elif mutation == 'summary_error':
                    events[0]['evidence_summary']['trial_evidence'][0]['error_sha256'] = 'b' * 64
                    events[2]['evidence_summary'] = copy.deepcopy(events[0]['evidence_summary'])
                elif mutation == 'missing_response':
                    events.pop()
                elif mutation == 'failed_response':
                    events[2]['status'] = 'error'
                elif mutation == 'empty_model':
                    events[2]['response_model'] = ''
                elif mutation == 'boolean_call':
                    raw['feedback_mismatches'][0]['call'] = True
                else:
                    events[1]['purpose'] = 'repair'
                revised, details = audit._supplement_llm_audit(raw, events, trials)
                self.assertFalse(details['applied'])
                self.assertEqual(revised, raw)

    def test_only_exact_240_tail_and_typed_failed_outcomes(self):
        for mutation in ('prefix', '239tail', 'different_tail', 'score', 'bool_vs_int', 'success', 'short_error'):
            with self.subTest(mutation=mutation):
                raw, events, trials = fixture()
                visible = events[1]['payload']['evidence'][0]
                if mutation == 'prefix':
                    visible['error'] = trials[0]['error'][:240]
                elif mutation == '239tail':
                    visible['error'] = trials[0]['error'][-239:]
                elif mutation == 'different_tail':
                    visible['error'] = 'X' + visible['error'][1:]
                elif mutation == 'score':
                    visible['score'] = 0.3
                elif mutation == 'bool_vs_int':
                    trials[0]['score'], visible['score'] = 0, False
                elif mutation == 'success':
                    trials[0]['status'] = visible['status'] = 'ok'
                else:
                    trials[0]['error'] = visible['error']
                bind_payload(events)
                revised, details = audit._supplement_llm_audit(raw, events, trials)
                self.assertFalse(details['applied'])
                self.assertEqual(revised, raw)

    def test_exact_source_last_wins_summary_projection(self):
        raw, events, trials = fixture()
        visible = copy.deepcopy(events[1]['payload']['evidence'][0])
        events[1]['payload']['parents'] = [visible]
        events[1]['payload']['evidence'][0]['error'] = 'different earlier representation'
        bind_payload(events)
        revised, details = audit._supplement_llm_audit(raw, events, trials)
        self.assertTrue(details['applied'])
        self.assertTrue(revised['passed'])

    def test_unrelated_errors_remain(self):
        raw, events, trials = fixture()
        other = {'call': 2, 'trial_id': 't_failed', 'reason': 'outcome_mismatch'}
        raw['feedback_mismatches'].append(other)
        revised, details = audit._supplement_llm_audit(raw, events, trials)
        self.assertTrue(details['applied'])
        self.assertFalse(revised['passed'])
        self.assertEqual(revised['feedback_mismatches'], [other])

    def test_other_arms_cannot_trigger_rule_and_raw_is_retained(self):
        raw, _, _ = fixture()
        frozen = {'llm_audit': raw, 'checks': {'llm_evidence_integrity': False}}
        for arm in ('v28', 'v29', 'unknown'):
            out = audit.supplement_frozen_audit(frozen, '/not/a/work/directory', arm=arm)
            self.assertEqual(out['raw_before_v29_compatibility'], frozen)
            self.assertFalse(out['v29_compatibility_audit']['applied'])
            self.assertEqual(out['llm_audit'], raw)

    def test_unpinned_source_never_applies(self):
        raw, events, trials = fixture()
        frozen = {'llm_audit': raw, 'checks': {'llm_evidence_integrity': False}}
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp)
            work = source / 'frankenml_runs' / 'run'
            work.mkdir(parents=True)
            for name in audit.V22_SOURCE_SHA256:
                (source / name).write_text('error[-240:]')
            (work / 'llm_events.jsonl').write_text('\n'.join(json.dumps(row) for row in events))
            (work / 'trials.json').write_text(json.dumps(trials))
            out = audit.supplement_frozen_audit(frozen, work, arm='v22')
        self.assertFalse(out['v29_compatibility_audit']['applied'])
        self.assertEqual(out['v29_compatibility_audit']['reason'], 'source_not_exact_pinned_v22')
        self.assertEqual(out['llm_audit'], raw)


if __name__ == '__main__':
    unittest.main()
