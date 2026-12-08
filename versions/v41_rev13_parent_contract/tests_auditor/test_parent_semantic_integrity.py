"""Exact-source context and post-response semantic boundaries; no API/fits."""
import copy
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import AsyncMock, patch

ROOT = Path(__file__).resolve().parents[3]
spec = importlib.util.spec_from_file_location('_rev13_parent_semantic_audit', ROOT/'scripts/audit_v41_rev13_tools.py')
audit = importlib.util.module_from_spec(spec); spec.loader.exec_module(audit)
WORK = ROOT/('experiments/v41_rev6_three_hour_20261025/comparison_three_hour/runs/s20261028/v41/'
    'original_regression/task/frankenml_runs/20261025T140449_f3b7371473db4b49b54d89c130edb147')


class ParentSemanticIntegrityTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(); self.addCleanup(self.tmp.cleanup)
        self.modules = audit.consumer_module().archive_modules(audit.ARCHIVE_PATH, audit.ARCHIVE_SHA256['v41'])
        _, self.llm = self.modules.__enter__(); self.addCleanup(self.modules.__exit__, None, None, None)
        self.env = patch.dict(os.environ, {'OPENAI_API_KEY':'offline-only', 'OPENAI_MODEL':'mimo-v2.6-flash',
            'OPENAI_BASE_URL':'https://opencode.ai/inference/go/openai/v1', 'FRANKEN_LLM_WIRE_POLICY':'fast_json'},clear=True)
        self.env.start(); self.addCleanup(self.env.stop)
        self.net = patch('socket.socket.connect',side_effect=AssertionError('network forbidden'))
        self.net.start(); self.addCleanup(self.net.stop)

    def captured_fixture(self):
        raw_bytes = (WORK/'llm_events.jsonl').read_bytes()
        self.assertEqual(hashlib.sha256(raw_bytes).hexdigest(), '1ff118d564af8627faf111b460d83223a4ec6f82976e2a6c3275365544093bb9')
        old = [json.loads(line) for line in raw_bytes.splitlines()]
        response = next(e for e in old if e['event']=='response' and e.get('call')==12)
        payload = next(e['payload'] for e in old if e['event']=='request_context' and e.get('call')==12)
        history = json.loads((WORK/'trials.json').read_text())
        self.task = payload['task']
        planner = self.llm.Planner(self.task, Path(self.tmp.name)/str(time.monotonic_ns()),
                                  time.monotonic()+10800, loop='adaptive')
        payload = planner._bound_context_payload(payload, 'planner')
        reply = {'model':'mimo-v2.6-flash','choices':[{'message':{'content':response['response']},'finish_reason':'stop'}],
                 'usage':{'prompt_tokens':20,'completion_tokens':20}}
        with patch.object(planner,'_compact_payload',return_value=payload), \
                patch.object(planner,'_sdk_chat',new=AsyncMock(return_value=reply)) as sdk:
            self.assertEqual(planner.propose({},history,history,120,{'max_new_candidates':1},evidence_key='captured'),[])
            self.assertEqual(sdk.await_count,1)
        events = [json.loads(line) for line in (planner.work_dir/'llm_events.jsonl').read_text().splitlines()]
        return events, planner

    def proof(self, events):
        return audit.atomic_planner_request_audit(events,self.llm)

    def test_exact_captured_rejection_has_bound_semantic_receipt_and_preserves_transport(self):
        events,planner = self.captured_fixture()
        proof = self.proof(events); self.assertTrue(proof['passed'],proof)
        native = audit.native_json_wire_audit(events,self.llm,task=self.task,usage=planner.summary())
        self.assertTrue(native['passed'],native)
        self.assertEqual([e['status'] for e in events if e['event']=='response'],['ok'])
        self.assertEqual([e['status'] for e in events if e['event']=='request_outcome'],['ok'])
        self.assertEqual(proof['semantic_admission_failures'][0]['reason'],'feature_request_schema')
        self.assertEqual(proof['terminal_failure']['category'],'semantic_admission')
        self.assertEqual(len(audit.REQUIRED_CHECKS),19)

    def test_missing_semantic_receipt_cannot_be_hidden_by_successful_http(self):
        events,_ = self.captured_fixture()
        events = [e for e in events if e['event']!='semantic_admission_failure']
        proof=self.proof(events); self.assertFalse(proof['passed'])
        self.assertTrue(any(e['reason']=='semantic_rejection_missing_prior_terminal_receipt' for e in proof['errors']))

    def test_forged_semantic_receipt_identity_reason_error_or_flags_fail(self):
        original,_ = self.captured_fixture()
        mutations = [lambda e:e['failure'].update(call=999), lambda e:e['failure'].update(request_sha256='0'*64),
            lambda e:e['failure'].update(request_bound=False),lambda e:e['failure'].update(automatic_retry=True),
            lambda e:e['failure'].update(reason='secondary_quality_rejected'),lambda e:e['failure'].update(stage='invented'),
            lambda e:e['failure'].update(proposal_sha256='0'*64),lambda e:e['failure'].update(error_sha256='0'*64),
            lambda e:e.update(quality_measured=True),lambda e:e.update(transport_outcome_modified=True)]
        for mutate in mutations:
            events=copy.deepcopy(original); mutate(next(e for e in events if e['event']=='semantic_admission_failure'))
            self.assertFalse(self.proof(events)['passed'])

    def test_no_role_can_request_after_semantic_failure_even_with_a_new_call(self):
        original,_ = self.captured_fixture()
        for role in ('planner','review','feature_coder','feature_code_repair','repair','feature_hypothesis'):
            events=copy.deepcopy(original)
            request=copy.deepcopy(next(e for e in events if e['event']=='request'))
            request.update(call=2,purpose=role,request_sha256='a'*64)
            events.append(request)
            proof=self.proof(events);self.assertFalse(proof['passed'])
            self.assertTrue(any(e['reason']=='atomic_request_after_terminal_failure' for e in proof['errors']))

    def test_delivered_parent_guidance_cannot_change_family_control_or_source(self):
        original,_ = self.captured_fixture()
        for mutation in ('drop','family','loss','source'):
            events=copy.deepcopy(original)
            constraint=next(e for e in events if e['event']=='request_context')['payload']['response_constraints']
            if mutation=='drop':constraint.pop('parent_capabilities')
            else:
                parent=constraint['parent_capabilities']['parents']['t011_195b92af']
                if mutation=='family':parent['family']='lightgbm'
                elif mutation=='loss':constraint['parent_capabilities']['families']['catboost']['residual_loss']['family_supported']=True
                else:constraint['parent_capabilities']['source_bindings_sha256']='0'*64
            proof=self.proof(events); self.assertFalse(proof['passed'])
            self.assertTrue(any(e['reason']=='atomic_parent_capabilities_missing_or_changed' for e in proof['errors']))

    def test_helper_source_pin_is_nonwaivable(self):
        events,_=self.captured_fixture()
        with patch.object(audit,'PARENT_CONTRACT_SOURCE_SHA256','0'*64):
            proof=audit.native_json_wire_audit(events,self.llm,task=self.task)
        self.assertFalse(proof['passed'])
        self.assertTrue(any(e['reason']=='parent_capability_source_changed' for e in proof['errors']))


if __name__=='__main__':unittest.main()
