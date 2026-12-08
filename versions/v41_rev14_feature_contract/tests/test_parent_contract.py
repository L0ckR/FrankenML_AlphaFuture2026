"""No-fit/no-network parent capability and actual captured-context contracts."""
import copy
import hashlib
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch
HERE=Path(__file__).resolve().parents[1]; ROOT=HERE.parents[1]
sys.path.insert(0,str(HERE/'src'))
import frankenml_parent_contract as pc
from frankenml_context import resolve_recipe_override
from frankenml_candidates import validate_candidate_semantics
from frankenml_qwen_tokens import count_text as count_tokens


def recipe(family='lightgbm',history=True,transform='none'):
    return {'family':family,'params':{},'features':({'temporal_history':{'time_column':'year',
        'keys':[['entity','size']],'residual_baseline':'last_mean'}} if history else {}),
        'target_transform':transform,'class_weight_power':0.0}

def payload(rec=None,task='regression',metric='rmse'):
    rec=rec or recipe()
    return {'task':{'task_type':task,'metric':metric},'measured_recipe_catalogue':{
        'scope':pc.CATALOGUE_SCOPE,'entries':[{'trial_id':'p','effective_config':copy.deepcopy(rec),
        'semantic_fingerprint':'measuredidentity'}],'unavailable_trial_ids':[]},'evidence':[],
        'parent_ids':['p'],'research_results':[]}

def captured(case,call):
    path=next((ROOT/'experiments/v41_rev6_three_hour_20261025').glob(
        'comparison_three_hour/runs/**/'+case+'/**/llm_events.jsonl'))
    events=[json.loads(x) for x in path.read_text().splitlines() if x.strip()]
    return next(e['payload'] for e in events if e.get('event')=='request_context' and e.get('call')==call)


class ParentContractTests(unittest.TestCase):
    def test_actual_incident_parent_is_explicit_unsupported_catboost(self):
        p=captured('original_regression',12);old=copy.deepcopy(p);c=pc.build_parent_capabilities(p)
        row=c['parents']['t011_195b92af']
        self.assertEqual(row['family'],'catboost');self.assertFalse(c['families'][row['family']]['residual_loss']['family_supported'])
        self.assertFalse(row['fair_current_recipe_applicable'])
        self.assertNotIn('residual_loss',pc._executor_parameters('catboost'))
        self.assertEqual(c['coverage']['visible_complete_parent_count'],25);self.assertEqual(p,old)
        pc.assert_parent_capabilities(p,c)

    def test_actual_classification_never_claims_fair_applicable(self):
        c=pc.build_parent_capabilities(captured('original_classification_shift',1))
        self.assertGreater(len(c['parents']),0)
        self.assertTrue(all(not row['fair_current_recipe_applicable'] for row in c['parents'].values()))
        self.assertTrue(all(not c['families'][row['family']]['residual_loss']['joint_compatible_overrides_may_enable_fair'] for row in c['parents'].values()))

    def test_fair_current_and_joint_override_distinction(self):
        p=payload(recipe(history=False,transform='log1p'));c=pc.build_parent_capabilities(p)
        state=c['families']['lightgbm']['residual_loss'];self.assertTrue(state['family_supported'])
        self.assertFalse(c['parents']['p']['fair_current_recipe_applicable']);self.assertTrue(state['joint_compatible_overrides_may_enable_fair'])
        row={'trial_id':'p','status':'ok','candidate':recipe(history=False,transform='log1p')}
        proposal={'parent_id':'p','overrides':{'target_transform':'none','params':{'residual_loss':'fair'},
            'features':{'temporal_history':recipe()['features']['temporal_history']}}}
        resolved=resolve_recipe_override(proposal,[row]);validate_candidate_semantics(resolved,task_type='regression',metric='rmse')
        self.assertTrue(pc.build_parent_capabilities(payload(resolved))['parents']['p']['fair_current_recipe_applicable'])

    def test_catboost_joint_changes_cannot_enable_family_control(self):
        p=payload(recipe('catboost'));c=pc.build_parent_capabilities(p)
        self.assertFalse(c['families']['catboost']['residual_loss']['joint_compatible_overrides_may_enable_fair'])
        with self.assertRaisesRegex(ValueError,'Unsupported params'):
            resolve_recipe_override({'parent_id':'p','overrides':{'params':{'residual_loss':'fair'}}},[
                {'trial_id':'p','status':'ok','candidate':recipe('catboost')}])

    def test_current_valid_lgb_residual_and_mae_restriction(self):
        self.assertTrue(pc.build_parent_capabilities(payload())['parents']['p']['fair_current_recipe_applicable'])
        self.assertFalse(pc.build_parent_capabilities(payload(metric='mae'))['parents']['p']['fair_current_recipe_applicable'])

    def test_missing_task_does_not_infer_regression(self):
        p=payload();p['task']={};c=pc.build_parent_capabilities(p)
        self.assertFalse(c['parents']['p']['fair_current_recipe_applicable']);self.assertFalse(c['families']['lightgbm']['residual_loss']['joint_compatible_overrides_may_enable_fair'])

    def test_duplicate_same_authority_exact_allowed_but_changes_rejected(self):
        p=payload();p['measured_recipe_catalogue']['entries']*=2
        c=pc.build_parent_capabilities(p);self.assertEqual(len(c['parents']),1);self.assertEqual(len(c['parents']['p']['source_paths']),2)
        p['measured_recipe_catalogue']['entries']=[copy.deepcopy(e) for e in p['measured_recipe_catalogue']['entries']]
        p['measured_recipe_catalogue']['entries'][1]['effective_config']['params']['num_leaves']=64
        with self.assertRaisesRegex(ValueError,'same-authority'):pc.build_parent_capabilities(p)

    def test_requested_vs_effective_normalization_not_false_conflict(self):
        p=payload();p['measured_recipe_catalogue']['entries'][0]['effective_config']['params']['num_leaves']=31
        p['evidence']=[{'trial_id':'p','status':'ok','score':1.0,'recipe_basis':'requested_candidate','candidate':recipe()}]
        c=pc.build_parent_capabilities(p);self.assertEqual(c['parents']['p']['source_paths'],['measured_recipe_catalogue.entries[0].effective_config'])
        p['evidence'][0]['candidate']['family']='catboost'
        with self.assertRaisesRegex(ValueError,'learner family'):pc.build_parent_capabilities(p)

    def test_exact_binding_detects_changed_source_and_pruned_evidence(self):
        p=payload();p.pop('measured_recipe_catalogue');p['evidence']=[{'trial_id':'p','status':'ok','score':1.0,'candidate':recipe()}]
        c=pc.build_parent_capabilities(p);p['evidence'][0]['candidate']['params']['num_leaves']=64
        with self.assertRaisesRegex(ValueError,'no longer match'):pc.assert_parent_capabilities(p,c)
        p['evidence']=[]
        with self.assertRaisesRegex(ValueError,'no longer match'):pc.assert_parent_capabilities(p,c)
        self.assertEqual(pc.build_parent_capabilities(p)['parents'],{})

    def test_no_arbitrary_nested_claim_or_queued_recipe_becomes_parent(self):
        p={'task':{'task_type':'regression','metric':'rmse'},'evidence':[],
            'claims':[{'trial_id':'fake','status':'ok','score':1.0,'candidate':recipe()}],
            'budget':{'remaining_builtin_recipes':[{'trial_id':'queued','candidate':recipe()}]},
            'recent_proposal_rejections':[{'trial_id':'bad','status':'ok','score':1.0,'candidate':recipe()}]}
        self.assertEqual(pc.build_parent_capabilities(p)['parents'],{})

    def test_bad_incomplete_nonfinite_and_secondary_records_not_completed_parents(self):
        p={'task':{'task_type':'regression','metric':'rmse'},'evidence':[]}
        for index,extra in enumerate([{'status':'failed'},{'score':float('inf')},{'score':True},
            {'training_completed':False},{'metadata':{'fit_capacity_complete':False}},
            {'purpose':'secondary_validation'},{'recipe_complete':False}]):
            p['evidence'].append({'trial_id':str(index),'status':'ok','score':1.0,'candidate':recipe(),**extra})
        self.assertEqual(pc.build_parent_capabilities(p)['parents'],{})

    def test_omitted_catalogue_not_empty_queue_or_inferred_capabilities(self):
        p={'task':{},'context_omissions':{'measured_recipe_catalogue':{'source_sha256':'source'}}}
        c=pc.build_parent_capabilities(p);self.assertEqual(c['coverage']['measured_catalogue_state'],'explicitly_omitted')
        self.assertIn('Not established',c['coverage']['unlisted_identity_meaning'])

    def test_ensemble_not_editable_and_ordinary_id_conflict_rejected(self):
        p=payload();p['evidence']=[{'trial_id':'ensemble','status':'ok','score':1.0,'candidate':{'family':'llm_ensemble'}}]
        c=pc.build_parent_capabilities(p);self.assertEqual(c['coverage']['noneditable_ensemble_ids'],['ensemble'])
        p['evidence'][0]['trial_id']='p'
        with self.assertRaisesRegex(ValueError,'ordinary and ensemble'):pc.build_parent_capabilities(p)

    def test_parser_executor_registry_drift_fails_without_silent_intersection(self):
        from frankenml_models import _ALLOWED
        with patch.dict(_ALLOWED,{'lightgbm':set(_ALLOWED['lightgbm'])-{'residual_loss'}}):
            with self.assertRaisesRegex(ValueError,'registry drift'):pc.build_parent_capabilities(payload())

    def test_source_hash_exact_values_and_transfer_no_autoswitch(self):
        p=payload();c=pc.build_parent_capabilities(p);source=p['measured_recipe_catalogue']['entries'][0]['effective_config']
        self.assertEqual(c['parents']['p']['recipe_sha256'],pc._sha(source))
        self.assertEqual(c['family_transfer']['tool'],'propose_family_transfer')
        self.assertFalse(c['family_transfer']['automatic_family_switch'])
        self.assertIn('Complete target-family',c['family_transfer']['params'])
        self.assertEqual(p['measured_recipe_catalogue']['entries'][0]['effective_config']['family'],'lightgbm')

    def test_nonfinite_recipe_and_untrusted_catalogue_fail(self):
        p=payload();p['measured_recipe_catalogue']['entries'][0]['effective_config']['params']['reg_lambda']=float('nan')
        with self.assertRaises(ValueError):pc.build_parent_capabilities(p)
        p=payload();p['measured_recipe_catalogue']['scope']='model claims'
        with self.assertRaisesRegex(ValueError,'catalogue contract'):pc.build_parent_capabilities(p)

    def test_aggregate_source_binding_and_shared_state_exact(self):
        p=payload();c=pc.build_parent_capabilities(p);r=c['parents']['p']
        expected=[{'parent_id':'p','authority':'worker_effective','bindings':[{'path':r['source_paths'][0],
            'sha256':pc._sha(p['measured_recipe_catalogue']['entries'][0]['effective_config'])}]}]
        self.assertEqual(c['source_bindings_sha256'],pc._sha(expected))
        self.assertEqual(c['states'][r['state_ref']]['residual_baseline'],'last_mean')
        damaged=copy.deepcopy(c);damaged['source_bindings_sha256']='0'*64
        with self.assertRaises(ValueError):pc.assert_parent_capabilities(p,damaged)

    def test_shared_global_parameter_reference_cannot_lie(self):
        p=payload();p['response_constraints']={'family_params_allowed_keys':{'lightgbm':[]}}
        with self.assertRaisesRegex(ValueError,'reference differs'):pc.build_parent_capabilities(p)

    def test_actual_additive_context_cost_with_original_hard_window(self):
        p=captured('original_regression',12);c=pc.build_parent_capabilities(p)
        before=json.dumps(p,ensure_ascii=False,separators=(',',':'));p['response_constraints']['parent_capabilities']=c
        after=json.dumps(p,ensure_ascii=False,separators=(',',':'))
        self.assertLess(count_tokens(after)+10328+1024+8192+1024,65536)
        self.assertGreater(len(after),len(before))
        huge=copy.deepcopy(p);huge['response_constraints']['parent_capabilities']['stress_unmodified_values']=[c]*20
        self.assertGreater(count_tokens(json.dumps(huge,ensure_ascii=False,separators=(',',':')))+10328+1024+8192+1024,65536)

class PackingIntegrationTests(unittest.TestCase):
    def planner(self,directory,task):
        import time
        import frankenml_llm as llm
        return llm.Planner(task,Path(directory),time.monotonic()+120,enabled=False,loop='adaptive')

    def test_actual_both_payloads_keep_exact_recipes_facts_and_fit_original_budget(self):
        import os,tempfile
        import frankenml_llm as llm
        for case,call in [('original_regression',12),('original_classification_shift',9)]:
            original=captured(case,call)
            with tempfile.TemporaryDirectory() as d,patch.dict(os.environ,{},clear=True):
                planner=self.planner(d,original['task']);packed=planner._bound_context_payload(original,'planner')
                self.assertEqual(packed['evidence'],original['evidence'])
                self.assertEqual(packed['measured_recipe_catalogue'],original['measured_recipe_catalogue'])
                self.assertEqual(packed['observed_facts'],original['observed_facts'])
                pc.assert_parent_capabilities(packed,packed['response_constraints']['parent_capabilities'])
                assessment=llm.ContextBudget.from_env().assess(planner._system('planner'),json.dumps(packed,ensure_ascii=False,separators=(',',':')),packing=True)
                self.assertTrue(assessment['fits']);self.assertEqual(assessment['window_tokens'],65536)
                self.assertEqual(planner.calls,0)

    def test_second_packing_pass_is_idempotent_on_both_actual_cases(self):
        import os,tempfile
        for case,call in [('original_regression',12),('original_classification_shift',9)]:
            source=captured(case,call)
            with tempfile.TemporaryDirectory() as d,patch.dict(os.environ,{},clear=True):
                p=self.planner(d,source['task']);first=p._bound_context_payload(source,'planner')
                second=p._bound_context_payload(first,'planner')
                self.assertEqual(first,second);self.assertEqual(p.calls,0)

    def test_low_hardcap_fails_before_api(self):
        import os,tempfile
        import frankenml_llm as llm
        with tempfile.TemporaryDirectory() as d,patch.dict(os.environ,{},clear=True):
            p=self.planner(d,{'task_type':'regression','metric':'rmse'})
            with self.assertRaises(llm.ContextPackingError):p._bound_context_payload(captured('original_regression',12),'planner',char_cap=1000)
            self.assertEqual(p.calls,0)

    def test_forged_projection_fails_before_api(self):
        import os,tempfile
        import frankenml_llm as llm
        with tempfile.TemporaryDirectory() as d,patch.dict(os.environ,{},clear=True):
            p=self.planner(d,{'task_type':'regression','metric':'rmse'})
            with patch.object(llm,'build_parent_capabilities',return_value={'parents':{}}),self.assertRaises(llm.ContextPackingError):
                p._bound_context_payload(captured('original_regression',12),'planner')
            self.assertEqual(p.calls,0)

    def test_projection_regenerated_from_final_visible_sources_not_pruned_indices(self):
        import os,tempfile
        import frankenml_context as context
        source={'task':{'task_type':'regression','metric':'rmse'},'profile':{},'budget':{},
            'evidence':[{'trial_id':x,'status':'ok','score':1.0,'candidate':recipe()} for x in ('first','second')],
            'research_results':[],'observed_facts':[]}
        real=context.bound_payload
        def packed(*args,**kwargs):
            result=real(*args,**kwargs);result['evidence']=result['evidence'][1:];return result
        with tempfile.TemporaryDirectory() as d,patch.dict(os.environ,{},clear=True),patch.object(context,'bound_payload',side_effect=packed):
            p=self.planner(d,source['task']);result=p._bound_context_payload(source,'planner')
            contract=result['response_constraints']['parent_capabilities']
            self.assertEqual(set(contract['parents']),{'second'})
            self.assertEqual(contract['parents']['second']['source_paths'][0],'evidence[0].candidate')
            pc.assert_parent_capabilities(result,contract)
            self.assertEqual(p.calls,0)

if __name__=='__main__':unittest.main()
