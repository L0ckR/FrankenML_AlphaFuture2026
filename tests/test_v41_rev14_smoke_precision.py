"""Exact clock arithmetic regression, using saved real OS timestamps only."""
import ast
import json
import math
from pathlib import Path
import unittest

ROOT=Path(__file__).resolve().parents[1]


def budget_check(path,claims):
    tree=ast.parse(path.read_text())
    expr=next(n.value for n in ast.walk(tree) if isinstance(n,ast.Assign)
              and any(isinstance(t,ast.Subscript) and isinstance(t.slice,ast.Constant)
                      and t.slice.value=='both_keep_full_10800_budget' for t in n.targets))
    return eval(compile(ast.Expression(expr),str(path),'eval'),{'__builtins__':{'all':all}}, {'claims':claims})


class SmokePrecision(unittest.TestCase):
    def setUp(self):
        self.old=ROOT/'scripts/smoke_v41_rev14_startup_handshake.py'
        self.new=ROOT/'scripts/smoke_v41_rev14_startup_handshake_v2.py'
        p=ROOT/'versions/v41_rev18_citation_scope/validation/startup_handshake_smoke_001/stub_regression_claim.json'
        self.claim=json.loads(p.read_text())

    def test_exact_real_timestamp_has_valid_addition_not_subtraction(self):
        self.assertEqual(self.claim['task_deadline_monotonic'],self.claim['claimed_monotonic']+10800)
        self.assertNotEqual(self.claim['task_deadline_monotonic']-self.claim['claimed_monotonic'],10800)
        self.assertFalse(budget_check(self.old,{'regression':{'claim':self.claim}}))
        self.assertTrue(budget_check(self.new,{'regression':{'claim':self.claim}}))

    def test_smallest_representable_shortening_still_fails(self):
        changed=dict(self.claim,task_deadline_monotonic=math.nextafter(self.claim['task_deadline_monotonic'],-math.inf))
        self.assertFalse(budget_check(self.new,{'regression':{'claim':changed}}))

    def test_subsecond_shortening_or_extension_still_fails(self):
        for delta in (-.001,.001):
            changed=dict(self.claim,task_deadline_monotonic=self.claim['task_deadline_monotonic']+delta)
            self.assertFalse(budget_check(self.new,{'regression':{'claim':changed}}))

    def test_only_assertion_changes_and_original_fail_is_preserved(self):
        old="v['claim']['task_deadline_monotonic']-v['claim']['claimed_monotonic']==10800"
        new="v['claim']['task_deadline_monotonic']==v['claim']['claimed_monotonic']+10800"
        self.assertEqual(self.new.read_text(),self.old.read_text().replace(old,new))
        p=ROOT/'versions/v41_rev18_citation_scope/validation/startup_handshake_smoke_001/summary.json'
        self.assertEqual(json.loads(p.read_text())['status'],'FAIL')


if __name__=='__main__':unittest.main()
