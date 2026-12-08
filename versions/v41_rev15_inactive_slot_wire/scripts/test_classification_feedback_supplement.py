"""Pure receipt-predicate tests; no actual helper stage, API, data or constructors."""
import importlib.util
from pathlib import Path
import unittest
p=Path(__file__).with_name('complete_classification_feedback.py')
s=importlib.util.spec_from_file_location('supplement',p);m=importlib.util.module_from_spec(s);s.loader.exec_module(m)
class PredicateTest(unittest.TestCase):
    def setUp(self):
        self.row={'production_request_outcome':'ok','actual_live_calls':1,'terminal_admission_failure':None,
            'raw_rejections':0,'max_batch_obeyed':True,'citations_bound':True,'no_pending_duplicates':True,'no_measured_duplicates':True,'passed':True}
        self.gate={'status':'PASS','fresh_feedback_checked':True}
    def test_novel_reply_pass(self):self.assertTrue(m.classify(self.row,self.gate)['feedback_chain_confirmed'])
    def test_duplicate_is_separate_from_admission(self):
        self.row.update(no_pending_duplicates=False,passed=False,production_admission_passed=False)
        result=m.classify(self.row,self.gate)
        self.assertTrue(result['production_admission_passed']);self.assertTrue(result['feedback_chain_confirmed'])
        self.assertFalse(result['bounded_novelty_passed']);self.assertFalse(result['original_recorder_passed'])
    def test_missing_feedback_gate_fail(self):self.assertFalse(m.classify(self.row,{})['feedback_chain_confirmed'])
    def test_transport_failure_fail(self):
        self.row['production_request_outcome']='error';self.assertFalse(m.classify(self.row,self.gate)['feedback_chain_confirmed'])
    def test_terminal_failure_fail(self):
        self.row['terminal_admission_failure']={'reason':'contract'};self.assertFalse(m.classify(self.row,self.gate)['feedback_chain_confirmed'])
    def test_valid_stop_reply_without_citations(self):
        self.row.update(valid_stop=True,citations_bound=False);self.assertTrue(m.classify(self.row,self.gate)['feedback_chain_confirmed'])
    def test_rejected_admission_not_pass(self):
        self.row['raw_rejections']=1;self.assertFalse(m.classify(self.row,self.gate)['feedback_chain_confirmed'])
if __name__=='__main__':unittest.main()
