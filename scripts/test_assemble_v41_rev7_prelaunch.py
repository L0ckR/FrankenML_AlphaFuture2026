"""Retirement-set invariants only; no constructor/model/network/process execution."""
import copy
from pathlib import Path
import unittest
import assemble_v41_rev7_prelaunch as assembly

class RetirementTests(unittest.TestCase):
    def setUp(self):
        r=assembly.runner
        self.actual=r.read(r.VALIDATION_STAGE_PINS['fresh_execution_contract']['path'])
        self.retired=r.read(r.VALIDATION_STAGE_PINS['fresh_execution_retirement']['path'])
        self.namespace={'boot_id':self.actual['actor']['boot_id'],'pid_namespace':self.actual['actor']['namespace']}
    def test_every_actual_actor_worker_and_descendant_is_retained(self):
        rows=assembly.validation_retirement_identities(self.actual,self.retired,self.namespace)
        self.assertEqual(len(rows),8)
        self.assertEqual({(r['pid'],r['start_ticks']) for r in rows},
                         {(r['pid'],r['start_ticks']) for r in self.retired['identities']})
    def test_omitted_observed_descendant_is_rejected(self):
        altered=copy.deepcopy(self.retired);altered['identities'].pop()
        with self.assertRaises(ValueError):assembly.validation_retirement_identities(self.actual,altered,self.namespace)
    def test_duplicate_or_forged_worker_is_rejected(self):
        for mutate in (lambda x:x['identities'].__setitem__(1,copy.deepcopy(x['identities'][0])),
                       lambda x:x['identities'][1].__setitem__('start_ticks','999999999')):
            altered=copy.deepcopy(self.retired);mutate(altered)
            with self.assertRaises(ValueError):assembly.validation_retirement_identities(self.actual,altered,self.namespace)
    def test_wrong_host_or_candidate_is_rejected(self):
        for field in ('boot_id','namespace'):
            altered=copy.deepcopy(self.retired);altered['identities'][0][field]='wrong'
            with self.assertRaises(ValueError):assembly.validation_retirement_identities(self.actual,altered,self.namespace)
        altered=copy.deepcopy(self.retired);altered['candidate_sha256']='0'*64
        with self.assertRaises(ValueError):assembly.validation_retirement_identities(self.actual,altered,self.namespace)
    def test_nonterminal_or_remaining_validation_is_rejected(self):
        for field,value in [('remaining',[self.actual['actor']]),('no_owned_validation_workers_remaining',False),('status','pending')]:
            altered=copy.deepcopy(self.retired);altered[field]=value
            with self.assertRaises(ValueError):assembly.validation_retirement_identities(self.actual,altered,self.namespace)

if __name__=='__main__':unittest.main(verbosity=2)
