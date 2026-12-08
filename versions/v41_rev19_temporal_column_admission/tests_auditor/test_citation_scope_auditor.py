"""Final delivered citation scope; source/metadata only, no API or model fits."""
from pathlib import Path
import ast, copy, hashlib, importlib.util, json, unittest, zipfile
from unittest.mock import patch
ROOT=Path(__file__).resolve().parents[3]
def load(name):
    spec=importlib.util.spec_from_file_location(name,ROOT/'scripts'/f'{name}.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module
A=load('audit_v41_rev19_tools')
OLD=load('audit_v41_rev18_tools')
HISTORICAL=ROOT/'experiments/v41_rev12_three_hour_20261025/comparison_three_hour/runs/s20261028/v41/original_classification_shift/task/frankenml_runs/20261025T214753_8619f8ea251d4defbbf401452ec618ec/llm_events.jsonl'

class CitationScopeAuditTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.context=A.consumer_module().archive_modules(A.ARCHIVE_PATH,A.ARCHIVE_SHA256['v41'])
        _,cls.planner=cls.context.__enter__()
    @classmethod
    def tearDownClass(cls):cls.context.__exit__(None,None,None)
    def setUp(self):
        self.block=patch('socket.socket',side_effect=AssertionError('network forbidden'))
        self.block.start();self.addCleanup(self.block.stop)
    def payload(self):
        p={'task':{'research_contract':'verified_evidence_v1'},'budget':{'max_new_candidates':1},
           'parent_ids':['new','old'],'measured_recipe_catalogue':{'entries':[{'trial_id':'old'},{'trial_id':'third'},{'trial_id':'new'}]},
           'observed_facts':[{'fact_id':'new:score','value':.63},{'fact_id':'third:score','value':.61},{'fact_id':'new:status','value':'ok'}]}
        p['response_constraints']=self.planner._planner_response_constraints(p)
        p['response_constraints']['evidence_claims']=self.planner._evidence_claims_response_contract(p)
        return p
    def audit(self,p):return A.typed_feature_response_contract_audit(p,self.planner)
    def test_exact_request_projection_and_missing_metric_identity(self):
        p=self.payload();c=p['response_constraints']['evidence_claims']
        self.assertTrue(self.audit(p)['passed']);self.assertEqual(c['recipe_ids_without_score_fact'],['old'])
        self.assertNotIn('score_examples',c);self.assertNotIn('examples_scope',c)
        self.assertEqual(c['items']['value_types'],['number','string','boolean']);self.assertIs(c['items']['null_allowed'],False)
    def test_tampered_guidance_rejected_even_when_producer_is_forged(self):
        mutations=[lambda c:c['items'].update(null_allowed=True),lambda c:c['items'].update(number_finite=False),
            lambda c:c['items'].update(value_types=['number','string','boolean','null']),
            lambda c:c.update(score_examples=[{'fact_id':'old:score','value':None}]),
            lambda c:c.update(score_examples=[{'fact_id':'new:score','value':.63}]),
            lambda c:c.update(recipe_ids_without_score_fact=[]),lambda c:c.pop('recipe_ids_without_score_fact'),
            lambda c:c.update(citation_scope='Allow guesses'),lambda c:c.update(examples_scope='These examples are mandatory'),
            lambda c:c['items'].update(value_source='Use hidden history'),lambda c:c.update(required_for='No claims required')]
        for change in mutations:
            p=self.payload();change(p['response_constraints']['evidence_claims'])
            with patch.object(self.planner,'_evidence_claims_response_contract',return_value=p['response_constraints']['evidence_claims']):
                with self.assertRaisesRegex(ValueError,'typed_citation_requirement'):self.audit(p)
    def test_null_nonfinite_bool_score_values_do_not_become_observed_metrics(self):
        from frankenml_research import validate_evidence_claims
        for value in (None,float('nan'),float('inf')):
            p=self.payload();p['observed_facts'][0]['value']=value
            with self.assertRaises((ValueError,TypeError)):self.audit(p)
            raw={'evidence_claims':[{'fact_id':'new:score','value':value}]}
            self.assertFalse(validate_evidence_claims(raw,[{'fact_id':'new:score','value':.63}],require=True)['passed'])
    def test_final_fact_removal_does_not_reuse_stale_example(self):
        p=self.payload();p['observed_facts']=p['observed_facts'][1:]
        with self.assertRaisesRegex(ValueError,'typed_citation_requirement'):self.audit(p)
    def test_hidden_catalogue_score_is_not_evidence(self):
        p=self.payload();p['measured_recipe_catalogue']['entries'][0]['score']=.99
        self.assertTrue(self.audit(p)['passed'])
        self.assertEqual(p['response_constraints']['evidence_claims']['recipe_ids_without_score_fact'],['old'])
    def test_identity_and_parent_visibility_changes_require_recomputed_projection(self):
        p=self.payload();p['measured_recipe_catalogue']['entries'].append({'trial_id':'missing'})
        with self.assertRaisesRegex(ValueError,'typed_citation_requirement'):self.audit(p)
        p=self.payload();p['parent_ids']=['third','new','new_missing_parent']
        with self.assertRaisesRegex(ValueError,'typed_citation_requirement'):self.audit(p)
    def test_all_current_facts_remain_valid_without_favored_examples(self):
        from frankenml_research import validate_evidence_claims
        p=self.payload();claim={'evidence_claims':[{'fact_id':'new:status','value':'ok'}]}
        self.assertTrue(validate_evidence_claims(claim,p['observed_facts'],require=True)['passed'])
        self.assertFalse(validate_evidence_claims({'evidence_claims':[{'fact_id':'new:score','value':True}]},p['observed_facts'],require=True)['passed'])
    def test_historical_bad_response_stays_unknown_fact_and_never_rewritten(self):
        from frankenml_research import validate_evidence_claims
        before=HISTORICAL.read_bytes();events=list(map(json.loads,before.decode().splitlines()))
        payload=next(e['payload'] for e in events if e['event']=='request_context' and e.get('call')==10)
        response=next(e for e in events if e['event']=='response' and e.get('call')==10)
        parsed=self.planner._extract_json(response['response']);candidate=parsed['candidates'];snapshot=copy.deepcopy(parsed)
        result=validate_evidence_claims(candidate,payload['observed_facts'],require=True)
        self.assertFalse(result['passed']);self.assertTrue(any(e.get('reason')=='unknown_fact' for e in result['errors']),result)
        self.assertEqual(candidate['evidence_claims'][1],{'fact_id':'t006_ffa58388:score','value':None})
        projected=self.planner._evidence_claims_response_contract(payload)
        self.assertIn('t006_ffa58388',projected['recipe_ids_without_score_fact'])
        self.assertNotIn('score_examples',projected)
        self.assertEqual(parsed,snapshot);self.assertEqual(HISTORICAL.read_bytes(),before)
        self.assertEqual(response['status'],'ok')
        self.assertTrue(any(e['event']=='semantic_admission_failure' and e['failure']['call']==10 and e['failure']['reason']=='ungrounded_evidence' for e in events))
        self.assertFalse(any(e['event']=='request' and e.get('call')==11 for e in events))
    def test_request_projection_does_not_make_historical_response_admissible(self):
        from frankenml_research import validate_evidence_claims
        events=list(map(json.loads,HISTORICAL.read_text().splitlines()))
        payload=copy.deepcopy(next(e['payload'] for e in events if e['event']=='request_context' and e.get('call')==10))
        raw=next(e['response'] for e in events if e['event']=='response' and e.get('call')==10)
        facts=copy.deepcopy(payload['observed_facts']);payload['response_constraints']['evidence_claims']=self.planner._evidence_claims_response_contract(payload)
        # Counterfactual current guidance only; raw historical request/response stay immutable.
        payload['response_constraints']['feature_controls']=self.planner._requested_feature_control_contract()
        self.assertTrue(self.audit(payload)['passed']);self.assertEqual(payload['observed_facts'],facts)
        self.assertFalse(validate_evidence_claims(self.planner._extract_json(raw)['candidates'],facts,require=True)['passed'])
    def test_all_existing_guards_and_response_audit_functions_unchanged(self):
        self.assertEqual(A.REQUIRED_CHECKS,OLD.REQUIRED_CHECKS);self.assertEqual(len(A.REQUIRED_CHECKS),19)
        def funcs(p):return {n.name:ast.dump(n,include_attributes=False) for n in ast.parse(p.read_text()).body if isinstance(n,ast.FunctionDef)}
        old=funcs(ROOT/'scripts/audit_v41_rev18_tools.py');new=funcs(ROOT/'scripts/audit_v41_rev19_tools.py')
        for name in ('audit_attempt','atomic_planner_request_audit','canonical_planner_envelope','singleton_envelope_receipt','prefit_rejection_audit','selected_ancestry_audit','component_publication_audit'):
            self.assertEqual(old[name],new[name],name)
        with zipfile.ZipFile(OLD.ARCHIVE_PATH) as z0,zipfile.ZipFile(A.ARCHIVE_PATH) as z1:
            self.assertEqual(set(z0.namelist()),set(z1.namelist()))
            different=[n for n in z0.namelist() if z0.read(n)!=z1.read(n)]
            self.assertEqual(set(different), {'frankenml_llm.py','frankenml_candidates.py','frankenml_supervised_features.py'})
            self.assertEqual(z0.read('frankenml_research.py'),z1.read('frankenml_research.py'))

if __name__=='__main__':unittest.main(verbosity=2)
