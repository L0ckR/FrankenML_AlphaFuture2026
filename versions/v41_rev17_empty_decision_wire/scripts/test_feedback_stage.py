"""Pure stage/predicate checks: no API, model/Planner constructors, data or fits."""
import argparse
import contextlib
import copy
import importlib.util
import io
import json
from pathlib import Path
import tempfile
import types
import unittest
from unittest.mock import patch
import zipfile

HERE = Path(__file__).resolve().parent


def load(name):
    spec = importlib.util.spec_from_file_location(name, HERE / (name + '.py'))
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    return module


helper = load('probe_empty_decision'); predicate = load('feedback_receipt')


def valid_row():
    return {'production_request_outcome': 'ok', 'actual_live_calls': 1, 'sdk_delegate_invocations': 1,
        'terminal_admission_failure': None, 'raw_rejections': 0, 'max_batch_obeyed': True,
        'citations_bound': True, 'parent_capabilities_source_bound': True,
        'no_pending_duplicates': True, 'no_measured_duplicates': True, 'passed': True,
        'production_admission_passed': True, 'accepted': [{'family': 'offline_fixture'}], 'actions': []}


def pending_row():
    return valid_row() | {'no_pending_duplicates': False, 'passed': False, 'production_admission_passed': False}


class Predicate(unittest.TestCase):
    def setUp(self): self.row = valid_row(); self.gate = {'status': 'PASS', 'fresh_feedback_checked': True}
    def test_novel_pass(self): self.assertTrue(predicate.classify(self.row, self.gate)['feedback_chain_confirmed'])
    def test_pending_duplicate_preserves_failure(self):
        row = pending_row(); prior = copy.deepcopy(row); result = predicate.classify(row, self.gate)
        self.assertTrue(result['feedback_chain_confirmed']); self.assertTrue(result['ordinary_novelty_duplicate_only'])
        self.assertFalse(result['original_recorder_passed']); self.assertFalse(result['bounded_novelty_passed'])
        self.assertFalse(result['followup_recipe_trained']); self.assertEqual(row, prior)
    def test_bad_gate_reject(self): self.assertFalse(predicate.classify(pending_row(), {})['feedback_chain_confirmed'])
    def test_bad_numeric_gate_reject(self):
        self.gate['fresh_feedback_checked'] = False
        self.assertFalse(predicate.classify(pending_row(), self.gate)['feedback_chain_confirmed'])
    def test_bad_transport_reject(self):
        self.row['production_request_outcome'] = 'error'
        self.assertFalse(predicate.classify(self.row, self.gate)['feedback_chain_confirmed'])
    def test_unexpected_second_http_reject(self):
        self.row['actual_live_calls'] = 2
        self.assertFalse(predicate.classify(self.row, self.gate)['feedback_chain_confirmed'])
    def test_parent_contract_not_bound_reject(self):
        self.row['parent_capabilities_source_bound'] = False
        self.assertFalse(predicate.classify(self.row, self.gate)['feedback_chain_confirmed'])
    def test_citation_error_not_novelty(self):
        self.row = pending_row(); self.row['citations_bound'] = False
        self.assertFalse(predicate.classify(self.row, self.gate)['feedback_chain_confirmed'])
    def test_terminal_admission_failure_not_novelty(self):
        self.row = pending_row(); self.row['terminal_admission_failure'] = {'reason': 'contract'}
        self.assertFalse(predicate.classify(self.row, self.gate)['feedback_chain_confirmed'])
    def test_parser_error_not_novelty(self):
        self.row = pending_row(); self.row['error_type'] = 'ValueError'
        self.assertFalse(predicate.classify(self.row, self.gate)['feedback_chain_confirmed'])
    def test_semantic_reject_not_novelty(self):
        self.row = pending_row(); self.row['raw_rejections'] = 1
        self.assertFalse(predicate.classify(self.row, self.gate)['feedback_chain_confirmed'])
    def test_extra_role_not_novelty(self):
        self.row = pending_row(); self.row['additional_role_requested'] = 'feature_code'
        self.assertFalse(predicate.classify(self.row, self.gate)['feedback_chain_confirmed'])
    def test_measured_duplicate_preserves_raw_failure_and_reply(self):
        self.row.update(no_measured_duplicates=False, passed=False, production_admission_passed=False)
        result = predicate.classify(self.row, self.gate)
        self.assertTrue(result['feedback_chain_confirmed']); self.assertFalse(result['original_recorder_passed'])
        self.assertTrue(result['measured_duplicate']); self.assertFalse(result['followup_recipe_trained'])
    def test_both_novelty_duplicate_kinds_are_ordinary(self):
        self.row = pending_row(); self.row['no_measured_duplicates'] = False
        self.assertTrue(predicate.classify(self.row, self.gate)['feedback_chain_confirmed'])
    def test_missing_duplicate_check_not_pass(self):
        self.row = pending_row(); self.row.pop('no_measured_duplicates')
        self.assertFalse(predicate.classify(self.row, self.gate)['feedback_chain_confirmed'])
    def test_valid_stop_allowed(self):
        self.row.update(accepted=[], valid_stop=True, citations_bound=False)
        self.assertTrue(predicate.classify(self.row, self.gate)['feedback_chain_confirmed'])
    def test_unknown_raw_failure_reject(self):
        self.row.update(passed=False, production_admission_passed=False)
        self.assertFalse(predicate.classify(self.row, self.gate)['feedback_chain_confirmed'])
    def test_duplicate_cannot_hide_multiple_decisions(self):
        self.row = pending_row(); self.row['accepted'] *= 2
        self.assertFalse(predicate.classify(self.row, self.gate)['feedback_chain_confirmed'])
    def test_nonboolean_novelty_is_unknown(self):
        self.row = pending_row(); self.row['no_measured_duplicates'] = 1
        self.assertFalse(predicate.classify(self.row, self.gate)['feedback_chain_confirmed'])


class Stage(unittest.TestCase):
    def simulate(self, regression, classification):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            def put(path, obj): path.write_text(json.dumps(obj)); return helper.pin(path)
            archive = root / 'fake.zip'
            with zipfile.ZipFile(archive, 'w') as z: z.writestr('offline_fixture.txt', 'MOCK ONLY')
            planfile = root / 'plan.json'; put(planfile, {'offline_test': True})
            replay = root / 'replay'; replay.mkdir(); put(replay / 'summary.json', {'status': 'PASS', 'plan': helper.pin(planfile)})
            creds = root / 'creds.json'; put(creds, {'OPENAI_MODEL': 'mimo-v2.6-flash'})
            plan = {'candidate_archive': helper.pin(archive), 'outputs': {'offline_replay': str(replay), 'feedback': str(root / 'feedback')},
                'decision_recorder': helper.pin(HERE / 'record_production_decision.py'),
                'feedback_classifier': helper.pin(HERE / 'feedback_receipt.py'), 'limitations': 'OFFLINE MOCK ONLY'}
            cases = [{'id': task, 'task': {'task_type': task}} for task in ('regression', 'classification')]
            calls = []
            def one(env, case, out):
                task = case['id']; calls.append(task); cell = out / task; cell.mkdir()
                row = copy.deepcopy(regression if task == 'regression' else classification)
                row.update(case=task, case_context=put(cell / 'case_context.json', case), wall_seconds=.01)
                put(cell / 'receipt.json', row)
                put(cell / 'pre_http_delivery_gate.json', {'status': 'PASS', 'fresh_feedback_checked': True})
                return row
            with patch.object(helper, 'verify_plan', return_value=plan), patch.object(helper, 'feedback_cases', return_value=cases), \
                 patch.object(helper, 'inventory', return_value={}), patch.object(helper, 'local_recorder', return_value=types.SimpleNamespace(one=one)), \
                 contextlib.redirect_stdout(io.StringIO()):
                code = helper.run(argparse.Namespace(plan=str(planfile), action='feedback', credentials=str(creds)))
            summary = helper.read(root / 'feedback/summary.json')
            receipts = [helper.read(p['path']) for p in summary['records']]
            return code, summary, calls, receipts
    def test_pending_regression_allows_first_classification_reply_once(self):
        code, summary, calls, receipts = self.simulate(pending_row(), valid_row())
        self.assertEqual(code, 0); self.assertEqual(calls, ['regression', 'classification'])
        self.assertTrue(summary['all_feedback_chains_confirmed']); self.assertFalse(summary['raw_recorder_all_passed'])
        self.assertEqual(summary['raw_novelty_failures_preserved'], 1); self.assertFalse(receipts[0]['passed'])
        self.assertEqual(summary['fits'], 0); self.assertFalse(summary['both_trainable'])
    def test_semantic_failure_stops_before_classification(self):
        row = pending_row(); row['terminal_admission_failure'] = {'reason': 'bad_control'}
        code, summary, calls, receipts = self.simulate(row, valid_row())
        self.assertEqual(code, 1); self.assertEqual(calls, ['regression'])
        self.assertFalse(summary['all_feedback_chains_confirmed'])
    def test_measured_regression_duplicate_allows_one_class_reply(self):
        row = valid_row(); row.update(no_measured_duplicates=False, passed=False, production_admission_passed=False)
        code, summary, calls, receipts = self.simulate(row, valid_row())
        self.assertEqual(code, 0); self.assertEqual(calls, ['regression', 'classification'])
        self.assertFalse(receipts[0]['passed']); self.assertEqual(summary['fits'], 0)
        self.assertEqual(summary['raw_novelty_failures_preserved'], 1)
    def test_both_feedbacks_duplicate_no_fits_or_repeat(self):
        row = valid_row(); row.update(no_measured_duplicates=False, passed=False, production_admission_passed=False)
        code, summary, calls, receipts = self.simulate(pending_row(), row)
        self.assertEqual(code, 0); self.assertEqual(calls, ['regression', 'classification'])
        self.assertTrue(summary['all_feedback_chains_confirmed']); self.assertEqual(summary['raw_novelty_failures_preserved'], 2)
        self.assertEqual(summary['fits'], 0); self.assertTrue(all(r['passed'] is False for r in receipts))


class HostProof(unittest.TestCase):
    def check(self, proof_host=None, runtime_host=None, actual_host=None,
              host_status='HOST_INCARNATION_CHANGED_HISTORICAL_RETIREMENT_PRESERVED', runtime_status='PASS'):
        with tempfile.TemporaryDirectory() as tmp:
            a = Path(tmp) / 'host.json'; b = Path(tmp) / 'runtime.json'
            dependency = Path(tmp) / 'dependency.json'; dependency.write_text('{}'); bound = helper.pin(dependency)
            ph = proof_host or helper.EXPECTED_HOST; rh = runtime_host or helper.EXPECTED_HOST
            a.write_text(json.dumps({'schema': 'v41_rev16_independent_host_resume_review_v1', 'status': host_status,
                'current_host': {'boot_id': ph['boot_id'], 'pid_namespace': ph['namespace'], 'pid1_comm': 'systemd'},
                'historical_cancellation_had_already_completed': True, 'old_pid_signals_forbidden': True,
                'no_new_full_wave_authorization': True, 'checks': [{'same_host_incarnation_present': False}],
                'historical_retirement': bound, 'historical_incident': bound, 'last_used_authorization': bound}))
            b.write_text(json.dumps({'schema': 'v41_rev16_resumed_runtime_verification_v1', 'status': runtime_status,
                'current_host': rh | {'pid1_comm': 'systemd'}, 'runtime': bound | {'status': 'verified'}, 'runtime_modified': False}))
            with patch.object(helper, 'host', return_value=actual_host or helper.EXPECTED_HOST):
                return helper.verify_current_host_proofs(helper.pin(a), helper.pin(b))
    def test_new_host_pinned(self): self.assertEqual(self.check(), helper.EXPECTED_HOST)
    def test_historical_host_cannot_substitute(self):
        with self.assertRaises(ValueError): self.check(proof_host={'boot_id': 'old', 'namespace': 'old'})
    def test_later_reboot_reject(self):
        with self.assertRaises(ValueError): self.check(actual_host={'boot_id': 'future', 'namespace': 'future'})
    def test_incomplete_runtime_reject(self):
        with self.assertRaises(ValueError): self.check(runtime_status='INCOMPLETE')
    def test_runtime_old_host_reject(self):
        with self.assertRaises(ValueError): self.check(runtime_host={'boot_id': 'old', 'namespace': 'old'})


class PreviousCancellation(unittest.TestCase):
    def check(self, changes=None, protocol_host=None):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); protocol=root/'protocol.json'; proof=root/'retired.json'
            protocol.write_text(json.dumps({'host_namespace':protocol_host or {
                'boot_id':helper.EXPECTED_HOST['boot_id'],'pid_namespace':helper.EXPECTED_HOST['namespace']}}))
            p=helper.pin(protocol)
            value={'status':'PASS_OWNED_RETIREMENT_VERIFIED','protocol_sha256':p['sha256'],
                'host':helper.EXPECTED_HOST,'owned_count':42,'watcher_count':1,'total_checked':43,
                'all_owned_processes_retired':True,'watcher_retired':True}
            value.update(changes or {});proof.write_text(json.dumps(value))
            return helper.verify_previous_cancellation(helper.pin(proof),p)
    def test_exact_43_current_host_retired(self):self.assertEqual(self.check()['total_checked'],43)
    def test_missing_watcher_retirement_reject(self):
        with self.assertRaises(ValueError):self.check({'watcher_retired':False})
    def test_wrong_identity_count_reject(self):
        with self.assertRaises(ValueError):self.check({'total_checked':42})
    def test_wrong_protocol_binding_reject(self):
        with self.assertRaises(ValueError):self.check({'protocol_sha256':'wrong'})
    def test_wrong_protocol_incarnation_reject(self):
        with self.assertRaises(ValueError):self.check(protocol_host={'boot_id':'old','pid_namespace':'old'})
    def test_fixed_deadline_is_current_cancelled_authorization(self):
        self.assertEqual(helper.FIXED_DEADLINE,'2026-10-25T23:53:41.759743Z')


if __name__ == '__main__': unittest.main()
