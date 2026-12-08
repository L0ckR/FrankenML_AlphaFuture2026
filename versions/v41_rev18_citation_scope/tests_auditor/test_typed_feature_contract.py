"""Independent malformed-guidance checks; metadata only, no API or training."""
from pathlib import Path
import ast
import copy
import importlib.util
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[3]
def load(name):
    spec=importlib.util.spec_from_file_location(name,ROOT/'scripts'/f'{name}.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module
A=load('audit_v41_rev18_tools')

class TypedFeatureAuditTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.context=A.consumer_module().archive_modules(A.ARCHIVE_PATH,A.ARCHIVE_SHA256['v41'])
        _,cls.planner=cls.context.__enter__()
    @classmethod
    def tearDownClass(cls):cls.context.__exit__(None,None,None)
    def payload(self,facts=None,verified=True):
        p={'task':{'research_contract':'verified_evidence_v1' if verified else 'none'},
           'observed_facts':[{'fact_id':'t0:score','value':1.25}] if facts is None else facts,
           'budget':{'max_new_candidates':1},'parent_ids':[]}
        p['response_constraints']=self.planner._planner_response_constraints(p)
        p['response_constraints']['evidence_claims']=self.planner._evidence_claims_response_contract(p)
        p['response_constraints']['parent_capabilities']=self.planner.build_parent_capabilities(p)
        return p
    def run_audit(self,p):return A.typed_feature_response_contract_audit(p,self.planner)
    def forged(self,p):
        return patch.object(self.planner,'_feature_control_contract',return_value=p['response_constraints']['feature_controls'])
    def test_valid_exact_guidance_is_not_server_schema(self):
        out=self.run_audit(self.payload());self.assertTrue(out['passed']);self.assertFalse(out['provider_enforced_schema']);self.assertFalse(out['response_semantically_accepted_by_this_proof'])
    def test_missing_guidance_rejected(self):
        p=self.payload();p['response_constraints'].pop('feature_controls')
        with self.assertRaisesRegex(ValueError,'projection_missing'):self.run_audit(p)
    def test_delivered_enum_tamper_rejected(self):
        p=self.payload();p['response_constraints']['feature_controls']['fitted_transforms']['numeric']['items']['kind_enum'].append('log_skew_placeholder')
        with self.assertRaisesRegex(ValueError,'projection_missing'):self.run_audit(p)
    def test_independent_enum_check_rejects_even_forged_producer(self):
        p=self.payload();p['response_constraints']['feature_controls']['fitted_transforms']['numeric']['items']['kind_enum'].append('log_skew_placeholder')
        with self.forged(p),self.assertRaisesRegex(ValueError,'kind_registry_changed'):self.run_audit(p)
    def test_independent_default_check_rejects_forged_producer(self):
        p=self.payload();p['response_constraints']['feature_controls']['fitted_transforms']['numeric']['items']['by_kind']['quantile_normal']['optional_fields']['n_quantiles']['default']=64
        with self.forged(p),self.assertRaisesRegex(ValueError,'kind_field_contract_changed'):self.run_audit(p)
    def test_independent_kind_bound_type_check_rejects_boolean(self):
        p=self.payload();p['response_constraints']['feature_controls']['fitted_transforms']['numeric']['items']['by_kind']['winsorize']['optional_fields']['lower']['minimum']=False
        with self.forged(p),self.assertRaisesRegex(ValueError,'kind_field_contract_changed'):self.run_audit(p)
    def test_independent_group_bound_type_rejects_boolean(self):
        p=self.payload();p['response_constraints']['feature_controls']['fitted_transforms']['groups']['items']['by']['minItems']=True
        with self.forged(p),self.assertRaisesRegex(ValueError,'group_contract_changed'):self.run_audit(p)
    def test_independent_families_rejects_forged_producer(self):
        p=self.payload();p['response_constraints']['feature_controls']['fitted_transforms']['supported_families'].append('text_linear')
        with self.forged(p),self.assertRaisesRegex(ValueError,'family_support_changed'):self.run_audit(p)
    def test_independent_source_pin_rejects_forged_producer(self):
        p=self.payload();p['response_constraints']['feature_controls']['validator_source_sha256']['frankenml_fitted_transforms.py']='0'*64
        with self.forged(p),self.assertRaisesRegex(ValueError,'validator_binding'):self.run_audit(p)
    def test_log_control_cannot_be_fitted_kind(self):
        p=self.payload();p['response_constraints']['feature_controls']['log_skew']['is_fitted_numeric_kind']=True
        with self.forged(p),self.assertRaisesRegex(ValueError,'log_feature_location_or_kind'):self.run_audit(p)
    def test_missing_citation_contract_rejected(self):
        p=self.payload();p['response_constraints'].pop('evidence_claims')
        with self.assertRaisesRegex(ValueError,'citation_requirement'):self.run_audit(p)
    def test_nonempty_facts_require_nonempty_claims(self):
        p=self.payload();p['response_constraints']['evidence_claims']['minItems']=0
        with self.assertRaisesRegex(ValueError,'citation_requirement'):self.run_audit(p)
    def test_empty_facts_do_not_invent_claims(self):
        p=self.payload(facts=[]);self.assertEqual(self.run_audit(p)['citation_min_items'],0)
    def test_nonverified_route_keeps_optional_claims(self):
        p=self.payload(verified=False);self.assertEqual(self.run_audit(p)['citation_min_items'],0)
    def test_final_catalogue_change_rejected(self):
        p=self.payload();p['observed_facts'].append({'fact_id':'t1:score','value':2.0})
        with self.assertRaisesRegex(ValueError,'citation_requirement'):self.run_audit(p)
    def test_atomic_request_integrates_guard(self):
        p=self.payload();p['response_constraints'].pop('feature_controls')
        events=[{'event':'request','call':1,'purpose':'planner','retry':0,'request_sha256':'a'*64},
                {'event':'request_context','call':1,'purpose':'planner','payload':p}]
        result=A.atomic_planner_request_audit(events,self.planner)
        self.assertFalse(result['passed']);self.assertTrue(any('typed_feature_projection_missing' in e['reason'] for e in result['errors']))
    def test_all19_full_qualifier_guards_retained(self):
        prior=load('audit_v41_rev13_tools');self.assertEqual(A.REQUIRED_CHECKS,prior.REQUIRED_CHECKS);self.assertEqual(len(A.REQUIRED_CHECKS),19)
        def audit_ast(p):
            tree=ast.parse(p.read_text());return ast.dump(next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='audit_attempt'),include_attributes=False)
        self.assertEqual(audit_ast(ROOT/'scripts/audit_v41_rev13_tools.py'),audit_ast(ROOT/'scripts/audit_v41_rev18_tools.py'))
    def test_actual_bad_transform_remains_rejected(self):
        candidate={'family':'lightgbm','params':{},'features':{'fitted_transforms':{'numeric':[{'column':'floor_area','kind':'log_skew_placeholder'}]}},'target_transform':'none','class_weight_power':0.0,'hypothesis':'placeholder','evidence_claims':[]}
        diagnostics=[];self.assertIsNone(self.planner.sanitize_candidate(candidate,diagnostics=diagnostics))
        self.assertEqual(diagnostics[0]['error'],"Unsupported numeric kind: 'log_skew_placeholder'")

if __name__=='__main__':unittest.main(verbosity=2)
