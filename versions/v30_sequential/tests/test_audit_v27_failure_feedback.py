import copy
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('audit_v27_failure_feedback', ROOT/'scripts/audit_v27_failure_feedback.py')
audit = importlib.util.module_from_spec(spec); spec.loader.exec_module(audit)


def sha(text): return hashlib.sha256(text.encode()).hexdigest()
def digest(value): return sha(json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False))


def fixture(tail=480, missing=False):
    code = 'def transform(frame):\n    return frame.copy()\n'
    recipe = {'family':'llm_ensemble', 'ensemble':{'method':'blend', 'weight_mode':'fixed',
        'weights':[0.4,0.6], 'members':[
            {'trial_id':'a', 'recipe':{'family':'linear','params':{'alpha':1.0},'feature_code':code}},
            {'trial_id':'b', 'recipe':{'family':'linear','params':{'alpha':2.0}}}]}}
    record = {'trial_id':'ensemble_4','status':'error','origin':'llm',
        'candidate':dict(recipe,parent_id='a'),
        # V27 atomic measured_recipe deliberately uses the locked candidate spec.
        'effective_config':{'family':'llm_ensemble','ensemble':{'untrusted':'not planner identity'}},
        'error':'trace-preface-'*300+'\nValueError: temporary synthetic failure',
        'failure':{'category':'execution','quality_measured':False}}
    measured = copy.deepcopy(recipe)
    base = measured['ensemble']['members'][0]['recipe']
    base['feature_code_sha256']=sha(base.pop('feature_code'))
    failure = {'trial_id':record['trial_id'],'status':'error','family':'llm_ensemble',
        'quality_measured':False,'failure':{'category':'execution','quality_measured':False},
        'exception_type':'ValueError','error':record['error'][-tail:],
        'error_sha256':sha(record['error']), 'requested_recipe_sha256':digest(measured),
        'effective_recipe_sha256':digest(measured), 'recipe_complete':not missing,
        'candidate':None if missing else measured}
    if missing:
        failure['recipe_missing']={'trial_id':record['trial_id'],'sha256':digest(measured),'reason':'payload_capacity'}
    payload={'latest_execution_failure':failure}
    request={'event':'request','call':3,'purpose':'planner','request_sha256':'a'*64,
        'payload_sha256':sha(json.dumps(payload,ensure_ascii=False)),
        'evidence_summary':{'trial_evidence':[{'trial_id':record['trial_id'],'status':'error',
                                               'error_sha256':sha(failure['error'])}]}}
    context={'event':'request_context','call':3,'purpose':'planner','payload':payload,
             'payload_sha256':request['payload_sha256']}
    return record, request, [request, context]


def reseal(request, events):
    payload=events[1]['payload']
    digest=sha(json.dumps(payload,ensure_ascii=False))
    request['payload_sha256']=digest
    events[1]['payload_sha256']=digest


class FailureFeedbackAuditTests(unittest.TestCase):
    def test_exact_atomic_recipe_source_hash_and_supported_tails(self):
        for size in (480,240,160):
            for missing in (False,True):
                with self.subTest(size=size,missing=missing):
                    row,request,events=fixture(size,missing)
                    before=copy.deepcopy((row,events))
                    proof=audit.verified_atomic_failure_feedback(row,request,events)
                    self.assertTrue(proof['passed'],proof)
                    self.assertEqual(audit.verify_failure_feedback([row],events),[
                        {'call':3,'trial_id':'ensemble_4','reason':'error_mismatch'}])
                    self.assertEqual((row,events),before)

    def test_raw_hash_and_delivered_summary_are_both_required(self):
        for location in ('raw','summary'):
            row,request,events=fixture()
            if location=='raw':
                events[1]['payload']['latest_execution_failure']['error_sha256']='b'*64
                reseal(request,events)
            else: request['evidence_summary']['trial_evidence'][0]['error_sha256']='b'*64
            self.assertEqual(audit.verify_failure_feedback([row],events),[])

    def test_prefix_wrong_tail_and_wrong_exception_rejected(self):
        for change in ('prefix','middle','exception','category'):
            row,request,events=fixture()
            failure=events[1]['payload']['latest_execution_failure']
            if change=='prefix': failure['error']=row['error'][:480]
            elif change=='middle': failure['error']='x'+row['error'][-479:]
            elif change=='exception': failure['exception_type']='TypeError'
            else: failure['failure']['category']='timeout'
            request['evidence_summary']['trial_evidence'][0]['error_sha256']=sha(failure['error'])
            reseal(request,events)
            self.assertEqual(audit.verify_failure_feedback([row],events),[])

    def test_atomic_recipe_member_change_and_hash_code_required(self):
        for mutation in ('member','parent','sha','source'):
            row,request,events=fixture()
            failure=events[1]['payload']['latest_execution_failure']
            if mutation=='member': failure['candidate']['ensemble']['members'][1]['recipe']['params']['alpha']=3.0
            elif mutation=='parent': failure['candidate']['parent_id']='a'
            elif mutation=='sha': failure['requested_recipe_sha256']='c'*64
            else: row['candidate']['ensemble']['members'][0]['recipe']['feature_code']+='\n# other'
            reseal(request,events)
            self.assertEqual(audit.verify_failure_feedback([row],events),[])

    def test_payload_identity_and_duplicate_context_rejected(self):
        row,request,events=fixture(); events[1]['payload_sha256']='d'*64
        self.assertEqual(audit.verify_failure_feedback([row],events),[])
        row,request,events=fixture(); events.append(copy.deepcopy(events[1]))
        self.assertEqual(audit.verify_failure_feedback([row],events),[])
        row,request,events=fixture(); events.append(copy.deepcopy(request))
        self.assertEqual(audit.verify_failure_feedback([row],events),[])
        row,request,events=fixture()
        self.assertEqual(audit.verify_failure_feedback([row,copy.deepcopy(row)],events),[])

    def test_does_not_waive_outcome_or_ordinary_recipe_failure(self):
        row,request,events=fixture(); request['evidence_summary']['trial_evidence'][0]['status']='ok'
        self.assertEqual(audit.verify_failure_feedback([row],events),[])
        row,request,events=fixture(); row['candidate']['family']='linear'
        self.assertEqual(audit.verify_failure_feedback([row],events),[])
        row,request,events=fixture(); row['status']='ok'
        self.assertEqual(audit.verify_failure_feedback([row],events),[])

    def test_existing_legacy_raw_hash_success_is_not_claimed_as_extension(self):
        row,request,events=fixture()
        request['evidence_summary']['trial_evidence'][0]['error_sha256']=sha(row['error'])
        self.assertEqual(audit.verify_failure_feedback([row],events),[])

    def test_no_stringification_nonfinite_or_unknown_values(self):
        for value in (float('nan'),float('inf'),object()):
            row,request,events=fixture()
            row['candidate']['ensemble']['members'][0]['recipe']['params']['alpha']=value
            self.assertEqual(audit.verify_failure_feedback([row],events),[])

    def test_exact_v27_context_producer_compatibility(self):
        sys.path.insert(0,str(ROOT/'src'))
        from frankenml_context import latest_execution_failure
        row,request,events=fixture()
        produced=latest_execution_failure([row])
        events[1]['payload']['latest_execution_failure']=produced
        request['evidence_summary']['trial_evidence'][0]['error_sha256']=sha(produced['error'])
        reseal(request,events)
        self.assertEqual(audit.verify_failure_feedback([row],events),[
            {'call':3,'trial_id':'ensemble_4','reason':'error_mismatch'}])


if __name__=='__main__': unittest.main()
