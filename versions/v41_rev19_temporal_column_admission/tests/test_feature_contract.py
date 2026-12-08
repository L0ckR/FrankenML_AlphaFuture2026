"""No-network/no-fit response contract checks against unchanged validators."""
import copy
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import socket
import sys
import tempfile
import time
import unittest
from unittest.mock import AsyncMock, patch

HERE=Path(__file__).resolve().parents[1];ROOT=HERE.parents[1]
sys.path.insert(0,str(HERE/'src'))
import frankenml_llm as llm
import frankenml_fitted_transforms as ft
from frankenml_candidates import normalize_fitted_feature_config, effective_config
from frankenml_qwen_tokens import count_text
spec=importlib.util.spec_from_file_location('historical_rev13_llm',ROOT/'versions/v41_rev13_parent_contract/src/frankenml_llm.py')
old=importlib.util.module_from_spec(spec);sys.modules[spec.name]=old;spec.loader.exec_module(old)
ENV={'OPENAI_API_KEY':'OFFLINE_ONLY','OPENAI_MODEL':'mimo-v2.6-flash','OPENAI_BASE_URL':'https://opencode.ai/inference/go/openai/v1',
     'FRANKEN_LLM_WIRE_POLICY':'fast_json','FRANKEN_LLM_TOOLKIT':'1','FRANKEN_BUDGET_MODE':'time'}

def capture(series,call):
    log=next((ROOT/'experiments'/series).glob('comparison_three_hour/runs/**/original_regression/**/llm_events.jsonl'))
    rows=[json.loads(line) for line in log.read_text().splitlines()]
    return log,rows,next(row['payload'] for row in rows if row.get('event')=='request_context' and row.get('call')==call)

def candidate(config):
    return {'family':'lightgbm','params':{},'features':{'fitted_transforms':config},'target_transform':'none',
        'class_weight_power':0.,'parent_id':None,'hypothesis':'Test the specified transform.'}

def sdk_response(value):
    return {'id':'offline','model':'mimo-v2.6-flash','choices':[{'message':{'content':json.dumps(value)},'finish_reason':'stop'}],
        'usage':{'prompt_tokens':20,'completion_tokens':40}}

class FeatureContractTests(unittest.TestCase):
    def setUp(self):
        self.env=patch.dict(os.environ,ENV,clear=True);self.env.start();self.addCleanup(self.env.stop)
        for mock in (patch.object(socket.socket,'connect',side_effect=AssertionError('No network')),
                     patch.object(ft.FittedTransforms,'fit',side_effect=AssertionError('No model/transform fit'))):
            mock.start();self.addCleanup(mock.stop)
    def test_exact_enums_defaults_capacities_and_source_identities(self):
        c=llm._feature_control_contract();f=c['fitted_transforms']
        self.assertEqual(f['numeric']['items']['kind_enum'],list(ft._KINDS))
        self.assertEqual(f['groups']['items']['statistics']['enum'],list(ft._STATISTICS))
        self.assertEqual(f['numeric']['maxItems'],ft.MAX_NUMERIC_SPECS);self.assertEqual(f['groups']['maxItems'],ft.MAX_GROUP_SPECS)
        self.assertEqual(f['max_output_columns'],ft.MAX_OUTPUT_COLUMNS)
        for name,digest in c['validator_source_sha256'].items():self.assertEqual(hashlib.sha256((HERE/'src'/name).read_bytes()).hexdigest(),digest)
        for kind in ft._KINDS:
            actual=ft.FittedTransforms({'numeric':[{'kind':kind,'column':'x'}]}).config['numeric'][0]
            defs=f['numeric']['items']['by_kind'][kind]
            self.assertEqual(set(defs['allowed_keys']),set(actual))
            for key,item in defs['optional_fields'].items():self.assertEqual(item['default'],actual[key])
    def test_supported_families_are_actual_normalizer_results(self):
        actual=[]
        for family in sorted(llm.FAMILIES):
            try:normalize_fitted_feature_config({'fitted_transforms':{'numeric':[{'kind':'winsorize','column':'x'}]}},family)
            except ValueError:continue
            actual.append(family)
        self.assertEqual(llm._feature_control_contract()['fitted_transforms']['supported_families'],actual)
    def test_valid_forms_preserve_canonical_math_inputs(self):
        configs=[None,{},*[{'numeric':[{'column':'x','kind':kind}]} for kind in ft._KINDS],
            {'groups':[{'by':['g'],'columns':['x'],'statistics':['count','mean']}]},
            {'numeric':[{'column':'x','kind':'winsorize','lower':0.,'upper':1.}]}]
        for config in configs:
            with self.subTest(config=config):
                raw=candidate(config);before=copy.deepcopy(raw);diagnostics=[]
                new=llm.sanitize_candidate(raw,diagnostics=diagnostics);prior=old.sanitize_candidate(raw)
                self.assertEqual(new,prior);self.assertEqual(raw,before);self.assertEqual(diagnostics,[])
                self.assertEqual(effective_config(new,task_type='regression',metric='rmse'),effective_config(prior,task_type='regression',metric='rmse'))
    def test_kind_error_is_exact_and_candidate_remains_rejected(self):
        raw=candidate({'numeric':[{'column':'x','kind':'log_skew_placeholder'}]});diagnostics=[]
        self.assertIsNone(old.sanitize_candidate(raw));self.assertIsNone(llm.sanitize_candidate(raw));self.assertIsNone(llm.sanitize_candidate(raw,diagnostics=diagnostics))
        self.assertEqual(diagnostics,[{'stage':'features.fitted_transforms','error_type':'ValueError','error':"Unsupported numeric kind: 'log_skew_placeholder'"}])
        self.assertNotIn('log_skew_placeholder',llm._feature_control_contract()['fitted_transforms']['numeric']['items']['kind_enum'])
    def test_separate_log_skew_not_rewritten_or_numeric_kind(self):
        raw=candidate(None);raw['features']={'log_skew':['x']}
        self.assertEqual(llm.sanitize_candidate(raw),old.sanitize_candidate(raw))
        ref=llm._feature_control_contract()['log_skew'];self.assertFalse(ref['is_fitted_numeric_kind']);self.assertTrue(ref['locations']['child'].endswith('.features.log_skew'))
        with self.assertRaises(ValueError):ft.FittedTransforms({'numeric':[{'column':'x','kind':'log_skew'}]})
    def test_numeric_types_bounds_and_allowed_keys_match_production(self):
        definition=llm._feature_control_contract()['fitted_transforms']['numeric']['items']['by_kind']['quantile_normal']['optional_fields']['n_quantiles']
        self.assertEqual((definition['minimum'],definition['maximum']),(2,256))
        for n in (2,256):ft.FittedTransforms({'numeric':[{'column':'x','kind':'quantile_normal','n_quantiles':n}]})
        for n in (True,False,1,257,2.,'128',None):
            with self.subTest(n=n),self.assertRaises(ValueError):ft.FittedTransforms({'numeric':[{'column':'x','kind':'quantile_normal','n_quantiles':n}]})
        for extra in ({'lower':.1},{'bogus':1}):
            with self.assertRaises(ValueError):ft.FittedTransforms({'numeric':[{'column':'x','kind':'quantile_normal',**extra}]})
    def test_winsorize_boundary_and_bool_rejections_unchanged(self):
        ft.FittedTransforms({'numeric':[{'column':'x','kind':'winsorize','lower':0,'upper':1}]})
        for lower,upper in ((True,.99),(.01,False),(-.1,1),(0,1.1),(.5,.5),(.8,.2),(float('nan'),.99)):
            with self.subTest(lower=lower,upper=upper),self.assertRaises(ValueError):ft.FittedTransforms({'numeric':[{'column':'x','kind':'winsorize','lower':lower,'upper':upper}]})
    def test_group_types_caps_and_unknown_statistics_rejected(self):
        ft.FittedTransforms({'groups':[{'by':['g','h'],'columns':['x'],'statistics':list(ft._STATISTICS)}]})
        for change in ({'by':[]},{'by':['a','b','c']},{'by':['g','g']},{'columns':['g']},{'statistics':['median']},{'statistics':[]},{'extra':1}):
            with self.subTest(change=change),self.assertRaises(ValueError):ft.FittedTransforms({'groups':[{'by':['g'],'columns':['x'],**change}]})
    def test_source_and_runtime_registry_drift_fail_closed(self):
        with patch.dict(llm._FEATURE_CONTROL_SOURCE_SHA256,{'frankenml_features.py':'0'*64}):
            with self.assertRaisesRegex(ValueError,'source changed'):llm._feature_control_contract()
        llm._feature_control_contract()
        with patch.object(ft,'_KINDS',ft._KINDS+('invented',)):
            with self.assertRaisesRegex(ValueError,'registry drift'):llm._feature_control_contract()
    def test_toolkit_disabled_does_not_advertise_fitted_transforms(self):
        with patch.dict(os.environ,{'FRANKEN_LLM_TOOLKIT':'0'}):
            self.assertEqual(llm._planner_response_constraints({})['feature_controls']['fitted_transforms'],{'enabled':False,'reason':'toolkit_disabled'})
            self.assertIsNone(llm.sanitize_candidate(candidate({'numeric':[{'column':'x','kind':'winsorize'}]})))
    def test_citation_minimum_matches_production_catalogue_requirement(self):
        for verified,facts,minimum in ((True,[],0),(True,[{'fact_id':'t:score','value':1.}],1),(False,[{'fact_id':'t:score','value':1.}],0)):
            value=llm._evidence_claims_response_contract({'task':{'research_contract':'verified_evidence_v1' if verified else 'none'},'observed_facts':facts})
            self.assertEqual(value['minItems'],minimum)
        with self.assertRaises(ValueError):llm._evidence_claims_response_contract({'task':{},'observed_facts':[{'fact_id':'x','value':{}}]})
    def test_actual_call2_replay_rejects_exact_error_and_blocks_all_followup_roles(self):
        log,rows,payload=capture('v41_rev8_three_hour_20261025',2)
        response=next(row for row in rows if row.get('event')=='response' and row.get('call')==2)
        raw=llm._extract_json(response['response']);history=json.loads((log.parent/'trials.json').read_text())
        with tempfile.TemporaryDirectory() as directory:
            planner=llm.Planner(payload['task'],Path(directory),time.monotonic()+10800,enabled=True,loop='adaptive');planner.calls=1
            transport=AsyncMock(return_value=sdk_response(raw))
            with patch.object(planner,'_compact_payload',return_value=payload),patch.object(planner,'_sdk_chat',new=transport):
                self.assertEqual(planner.propose({},history,history,120,{'max_new_candidates':1},evidence_key='before'),[])
            self.assertEqual(transport.await_count,1);self.assertEqual(planner._terminal_admission_failure['reason'],'candidate_schema')
            events=[json.loads(line) for line in (Path(directory)/'llm_events.jsonl').read_text().splitlines()]
            failure=next(row for row in events if row['event']=='semantic_admission_failure')
            self.assertEqual(failure['error'],"features.fitted_transforms: ValueError: Unsupported numeric kind: 'log_skew_placeholder'")
            self.assertEqual([row['status'] for row in events if row['event']=='response'],['ok'])
            with patch.object(planner,'_sdk_chat',new=AsyncMock(side_effect=AssertionError('No retry'))):
                for role in ('planner','review','feature_hypothesis','feature_coder','feature_code_repair','repair'):
                    self.assertIsNone(planner._chat(role,{'task':payload['task']},remaining_seconds=120))
            self.assertEqual(planner.calls,2)
    def test_empty_claims_independently_remain_rejected(self):
        _,_,payload=capture('v41_rev8_three_hour_20261025',2)
        audit=llm.validate_evidence_claims({'evidence_claims':[]},payload['observed_facts'])
        self.assertFalse(audit['passed']);self.assertIn({'reason':'missing_evidence_claims'},audit['errors'])
    def test_packed_exact_contexts_keep_facts_parents_and_typed_contract(self):
        for series,call in [('v41_rev8_three_hour_20261025',2),('v41_rev6_three_hour_20261025',12)]:
            with self.subTest(series=series),tempfile.TemporaryDirectory() as directory:
                _,_,payload=capture(series,call)
                new=llm.Planner(payload['task'],Path(directory)/'new',time.monotonic()+10800,enabled=False,loop='adaptive')
                prior=old.Planner(payload['task'],Path(directory)/'old',time.monotonic()+10800,enabled=False,loop='adaptive')
                packed=new._bound_context_payload(copy.deepcopy(payload),'planner');baseline=prior._bound_context_payload(copy.deepcopy(payload),'planner')
                self.assertEqual(packed['observed_facts'],baseline['observed_facts'])
                self.assertEqual(packed['response_constraints']['parent_capabilities'],baseline['response_constraints']['parent_capabilities'])
                self.assertEqual(packed.get('measured_recipe_catalogue'),baseline.get('measured_recipe_catalogue'))
                self.assertEqual(packed['response_constraints']['feature_controls'],llm._requested_feature_control_contract())
                self.assertEqual(packed['response_constraints']['evidence_claims'],llm._evidence_claims_response_contract(packed))
                overhead=len(json.dumps(packed,separators=(',',':')))-len(json.dumps(baseline,separators=(',',':')))
                self.assertLess(overhead,4000)
                repeated=new._bound_context_payload(copy.deepcopy(packed),'planner');self.assertEqual(repeated,packed)

if __name__=='__main__':unittest.main(verbosity=2)
