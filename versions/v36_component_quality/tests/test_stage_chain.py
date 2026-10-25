"""Incomplete, inconsistent and valid stage chains on synthetic metadata."""
import copy
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

PATH = Path(__file__).resolve().parents[1] / 'scripts/stage_chain.py'
SPEC = importlib.util.spec_from_file_location('stage_chain_v36', PATH)
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


class StageObservationTests(unittest.TestCase):
    def trace(self, *, outcome_hash='hash1', outcome_status='ok', worker_started=True,
              feedback_answered=True, provenance_hash='hash1'):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            trial = root/'trials/t123'; trial.mkdir(parents=True)
            (trial/'candidate.json').write_text(json.dumps({'origin':'llm','family':'linear',
                'proposal_provenance':{'call':1,'request_sha256':provenance_hash}}))
            (trial/'evidence.json').write_text(json.dumps({'status':'ok', 'worker_started':worker_started,
                'training_started':True,'training_completed':True,'execution':{'status':'ok','returncode':0}}))
            events = [
                {'event':'request','call':1,'request_sha256':'hash1'},
                {'event':'request_context','call':1,'payload':{'secret':'DO_NOT_PRINT'}},
                {'event':'response','call':1,'response':'DO_NOT_PRINT'},
                {'event':'request_outcome','call':1,'request_sha256':outcome_hash,'status':outcome_status,'response_received':True},
                {'event':'request','call':2,'request_sha256':'hash2','evidence_summary':{
                    'trial_evidence':[{'trial_id':'t123','status':'ok','score':123456789}]}},
            ]
            if feedback_answered:
                events.append({'event':'request_outcome','call':2,'request_sha256':'hash2','status':'ok','response_received':True})
            (root/'llm_events.jsonl').write_text('\n'.join(map(json.dumps,events))+'\n{"event":')
            original_open = Path.open
            def safe_open(path,*args,**kwargs):
                self.assertIn(path.name, {'candidate.json','evidence.json','llm_events.jsonl'})
                return original_open(path,*args,**kwargs)
            with patch.object(Path,'open',safe_open):
                result = MODULE.observe(root)
            self.assertNotIn('DO_NOT_PRINT',json.dumps(result))
            self.assertNotIn('123456789',json.dumps(result))
            self.assertEqual(result['qualification'],'not_evaluated')
            self.assertEqual(result['unparsed_jsonl_lines'],1)
            return result, result['trials'][0]

    def test_complete_live_feedback_chain_has_separate_stage_proofs(self):
        _, trial = self.trace()
        self.assertTrue(trial['proposal_response_success'])
        self.assertTrue(trial['training_completed_with_execution_proof'])
        self.assertTrue(trial['feedback_answered'])

    def test_same_call_different_hash_cannot_prove_success(self):
        _,trial=self.trace(outcome_hash='unrelated')
        self.assertFalse(trial['proposal_response_success'])

    def test_unbound_candidate_is_not_a_proven_live_proposal(self):
        _,trial=self.trace(provenance_hash='fabricated')
        self.assertFalse(trial['proposal_request_observed'])

    def test_success_status_does_not_replace_worker_start_evidence(self):
        _,trial=self.trace(worker_started=False)
        self.assertFalse(trial['training_completed_with_execution_proof'])

    def test_sent_feedback_is_not_yet_answered_feedback(self):
        summary,trial=self.trace(feedback_answered=False)
        self.assertEqual(len(trial['feedback_requests']),1)
        self.assertFalse(trial['feedback_answered'])
        self.assertEqual(summary['pending_requests'],1)

    def test_failed_response_is_not_success(self):
        _,trial=self.trace(outcome_status='timeout')
        self.assertFalse(trial['proposal_response_success'])


if __name__=='__main__':
    unittest.main()
