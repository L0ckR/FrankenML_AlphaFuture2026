"""V35 qualification stays fail-closed outside its exact prospective proof."""
import copy
from pathlib import Path
import sys
import unittest
ROOT=Path(__file__).resolve().parents[3]
sys.path[:0]=[str(ROOT),str(ROOT/'scripts')]
import audit_v35_tools as audit
import audit_v35_atomic_ensemble as atomic

class QualifierContractTests(unittest.TestCase):
    def test_old_archives_cannot_be_requalified_by_production_v35(self):
        for sha in ['fe4b910a609af90038b2b9dd16d8c15c1e22bae65524e9fc833a634fb5e01ea0',
                    'cd4c0836581da71ef28a0cc4fe13ba7b09c740ba5415b11adb49057886c0ed1a', '0'*64]:
            self.assertNotIn(sha,atomic.ALLOWED_ARCHIVES)
            with self.assertRaises(ValueError):audit.private_tools(sha)

    def test_exact_schema_proof_cannot_waive_unrelated_failure(self):
        expected={'reason':'atomic_recipe_integrity','trial_id':'t1','detail':'atomic recipe lacks exact compiled LLM action'}
        missing={'reason':'missing_repair_provenance','trial_id':'t1'}
        raw={'integrity':{'passed':False,'errors':[expected,missing]}}
        out=audit.remove_exact_errors(raw,[expected],proof_passed=True,scope='test')
        self.assertEqual(out['integrity'],{'passed':False,'errors':[missing]})
        self.assertEqual(out['raw_before_v35_exact_schema_supplement'],raw)
        self.assertEqual(len(raw['integrity']['errors']),2)
        for invalid in [False,None,1]:
            self.assertEqual(audit.remove_exact_errors(raw,[expected],proof_passed=invalid,scope='test')['integrity'],raw['integrity'])

    def test_false_gate_without_enumerated_error_stays_false(self):
        raw={'integrity':{'passed':False,'errors':[]}}
        self.assertFalse(audit.remove_exact_errors(raw,[],proof_passed=True,scope='test')['integrity']['passed'])

    def test_secondary_fact_supplement_requires_exact_call_fact_and_positive_proof(self):
        identity='research_000:secondary.candidate.secondary_01.temporal_history.key.0.cold.rmse'
        good={'reason':'research_fact_source_mismatch','call':2,'fact_id':identity}
        bad={'reason':'physical_source_missing','trial_id':'research_000'}
        raw={'research_audit':{'passed':False,'errors':[good,bad]},'checks':{}}
        proof={'secondary_fact_integrity':{'passed':True,'proofs':[{'call':2,'fact_id':identity}]}}
        out=audit.secondary_fact_supplement(raw,proof)
        self.assertEqual(out['research_audit']['errors'],[bad])
        self.assertFalse(out['checks']['research_evidence_integrity'])
        self.assertEqual(out['v35_secondary_fact_audit']['raw_research_audit'],raw['research_audit'])
        for modified in [{'call':3,'fact_id':identity},{'call':2,'fact_id':'research_000:score'}]:
            p=copy.deepcopy(proof);p['secondary_fact_integrity']['proofs']=[modified]
            self.assertEqual(audit.secondary_fact_supplement(raw,p)['research_audit'],raw['research_audit'])

    def test_refit_cannot_override_failed_recipe_admission(self):
        raw={'checks':{},'v35_tools_audit':{'whole_recipe_admission':{'integrity':{'passed':False}}}}
        kw=dict(publication={'passed':True},wire={'passed':True},treatment={'passed':True},ancestry={'passed':True},repair={'passed':False},
            sequential={'passed':True},response_contract={'passed':True},config_match=True,split_match=True,secondary_budget={'passed':True})
        checks=audit.finalize_checks(raw,**kw)
        self.assertFalse(checks['confirmation_refit_integrity']);self.assertFalse(checks['repair_provenance'])
        self.assertFalse(all(checks.values()))

if __name__=='__main__':unittest.main()
