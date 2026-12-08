"""Offline column admission and synthetic encoder equivalence; no estimator/API."""
import ast,copy,hashlib,importlib.util,json,os,socket,sys,tempfile,time,unittest
from pathlib import Path
from unittest.mock import AsyncMock,patch
import numpy as np
import pandas as pd
HERE=Path(__file__).resolve().parents[1];ROOT=HERE.parents[1];sys.path.insert(0,str(HERE/'src'))
import frankenml_llm as llm
import frankenml_candidates as candidates
import frankenml_supervised_features as sf
import frankenml_models as models
from frankenml_context import resolve_recipe_override

def load(name,path):
 spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec);sys.modules[name]=m;spec.loader.exec_module(m);return m
old=load('rev18_llm_columns',ROOT/'versions/v41_rev18_citation_scope/src/frankenml_llm.py')
old_encoder=load('rev18_encoder_columns',ROOT/'versions/v41_rev18_citation_scope/src/frankenml_supervised_features.py')
ENV={'OPENAI_API_KEY':'OFFLINE_ONLY','OPENAI_MODEL':'mimo-v2.6-flash','OPENAI_BASE_URL':'https://opencode.ai/inference/go/openai/v1','FRANKEN_LLM_WIRE_POLICY':'fast_json','FRANKEN_LLM_TOOLKIT':'1','FRANKEN_BUDGET_MODE':'time'}
WORK=ROOT/'experiments/v41_rev14_three_hour_20261026/comparison_three_hour/runs/s20261028/v41/original_regression/task/frankenml_runs/20261025T234937_a3f76ad365944bfc9758a91806b3bf02'

def incident():
 for name,digest in {'llm_events.jsonl':'998358d2e1199c8416d83dd8b92e0d89627527a0bb5b95051dd8f3199576ea26',
  'trials.json':'3a0cb771e25ce8f0db618bc79ae7d0adeb1c6a5e168d5da7600f104fe0212cff',
  'profile.json':'9ad777eea381686bb3336588d0b2bc52adad23f2accec00b15cbe6260701a20f'}.items():
  assert hashlib.sha256((WORK/name).read_bytes()).hexdigest()==digest
 rows=[json.loads(l) for l in (WORK/'llm_events.jsonl').read_text().splitlines()]
 response=next(x for x in rows if x.get('event')=='response' and x.get('call')==7)
 payload=next(x['payload'] for x in rows if x.get('event')=='request_context' and x.get('call')==7)
 history=json.loads((WORK/'trials.json').read_text());history=[x for x in history if x.get('trial_id')!='t015_d42de344']
 profile=json.loads((WORK/'profile.json').read_text())
 return response,payload,history,profile

def recipe(features=None,**extra):return {'family':'lightgbm','params':{},'features':features or {},**extra}
def profile():return {'target':'label','columns':['time','a','b','x','y'],'n_features':5}
def history(**extra):return {'time_column':'time','keys':[['a','b']],**extra}

class TemporalAdmissionTests(unittest.TestCase):
 def setUp(self):
  for guard in [patch.dict(os.environ,ENV,clear=True),patch.object(socket.socket,'connect',side_effect=AssertionError('No network')),
      patch.object(models,'fit_predict',side_effect=AssertionError('No estimator fit'))]:guard.start();self.addCleanup(guard.stop)

 def test_exact_stopped_response_rejected_before_queue_and_next_api_latched(self):
  response,payload,measured,p=incident();raw=llm._extract_json(response['response']);values,_=llm.validate_planner_envelope(raw)
  self.assertEqual(payload['profile']['target'],p['target']);self.assertEqual(payload['task']['target'],p['target'])
  self.assertEqual([row['name'] for row in payload['profile']['schema']],p['columns'])
  self.assertNotIn(p['target'],p['columns']);original_facts=copy.deepcopy(payload['observed_facts'])
  resolved=resolve_recipe_override(values[0],measured);item=llm.sanitize_candidate(resolved)
  self.assertEqual(old.preflight_candidate_columns(item,p),{'status':'deferred','reason':'requires_actual_temporal_representation'})
  with self.assertRaisesRegex(ValueError,'Target is label-only.*site_eui'):llm.preflight_candidate_columns(item,p)
  with tempfile.TemporaryDirectory() as directory:
   planner=llm.Planner(payload['task'],Path(directory),time.monotonic()+10800,enabled=True,loop='adaptive');planner.calls=6
   sdk=AsyncMock(return_value={'choices':[{'message':{'content':response['response']},'finish_reason':'stop'}],'usage':{'prompt_tokens':10,'completion_tokens':10}})
   with patch.object(planner,'_compact_payload',return_value=copy.deepcopy(payload)),patch.object(planner,'_sdk_chat',sdk):
    accepted=planner.propose(p,measured,measured,120,{'max_new_candidates':1},evidence_key='rev19_exact_stopped_call7')
   self.assertEqual(accepted,[]);self.assertEqual(sdk.await_count,1);self.assertIsNotNone(planner._terminal_admission_failure)
   records=[json.loads(l) for l in (Path(directory)/'llm_events.jsonl').read_text().splitlines()]
   rejected=next(x for x in records if x['event']=='proposal_rejected');self.assertEqual(rejected['reason'],'unknown_feature_column')
   self.assertIn('site_eui',rejected['error']);self.assertEqual(next(x for x in records if x['event']=='response')['response'],response['response'])
   with patch.object(planner,'_sdk_chat',AsyncMock(side_effect=AssertionError('No next request'))):
    self.assertIsNone(planner._chat('planner',payload,remaining_seconds=120))
   self.assertEqual(planner.calls,7);self.assertEqual(payload['observed_facts'],original_facts)

 def test_target_rejected_across_explicit_controls_before_all_deferrals(self):
  cases=[{'selected_columns':['label']},{'drop_columns':['label']},{'text_columns':['label']},
   {'log_skew':['label']},{'log_skewed':['label']},{'pairwise':[['label','x']]},
   {'category_interactions':[['label','a']]},{'fitted_transforms':{'numeric':[{'column':'label','kind':'winsorize'}]}},
   {'fitted_transforms':{'groups':[{'by':['label'],'columns':['x']}]}},
   {'fitted_transforms':{'groups':[{'by':['a'],'columns':['label']}]}},
   {'temporal_history':history(time_column='label')}, {'temporal_history':history(keys=[['a','label']])},
   {'temporal_history':history(lag_columns=['label'])}]
  for feature in cases:
   for p in [profile(),{'target':'label'}]:
    for code in [None,'def transform(frame):\n return frame']:
     with self.subTest(feature=feature,complete='columns' in p,code=bool(code)),self.assertRaisesRegex(ValueError,'Target is label-only'):
      llm.preflight_candidate_columns(recipe(feature,**({'feature_code':code} if code else {})),p)
  for p in [profile(),{'target':'label'}]:
   for code in [None,'code']:
    with self.assertRaisesRegex(ValueError,'Target is label-only'):
     llm.preflight_candidate_columns(recipe({'temporal_history':history()},cleaning={'columns':['label']},**({'feature_code':code} if code else {})),p)

 def test_raw_cleaning_cannot_use_temporal_outputs_but_generated_is_deferred(self):
  c=recipe({'temporal_history':history()},cleaning={'columns':['__history_0_mean']})
  with self.assertRaisesRegex(ValueError,'Unknown requested'):llm.preflight_candidate_columns(c,profile())
  c['cleaning']['columns']=['x'];self.assertEqual(llm.preflight_candidate_columns(c,profile())['status'],'validated')
  c['cleaning']['columns']=['generated_value'];c['feature_code']='code'
  self.assertEqual(llm.preflight_candidate_columns(c,profile()),{'status':'deferred','reason':'requires_actual_generated_representation'})

 def test_exact_history_names_admit_raw_and_generated_schema_without_aliases(self):
  names=candidates.temporal_history_feature_names(profile()['columns'],1,1,include_time_gap=True,include_target_trend=True)[0]
  for name in names.values():
   f={'temporal_history':history(lag_columns=['x'],include_time_gap=True,include_target_trend=True),
      'fitted_transforms':{'groups':[{'by':['a'],'columns':[name]}]}}
   self.assertEqual(llm.preflight_candidate_columns(recipe(f),profile())['status'],'validated')
  for name in ['imaginary','__history_0_fake','__history_1_mean','__history_0_lag1_previous']:
   with self.assertRaisesRegex(ValueError,'Unknown requested'):
    llm.preflight_candidate_columns(recipe({'temporal_history':history(lag_columns=['x']),'selected_columns':[name]}),profile())
  for override in [{'time_column':'absent'},{'keys':[['a','absent']]},{'lag_columns':['absent']}]:
   with self.assertRaisesRegex(ValueError,'Unknown requested'):llm.preflight_candidate_columns(recipe({'temporal_history':history(**override)}),profile())

 def test_auto_lag_allows_only_finite_exact_possible_names(self):
  for name,status in [('x','validated'),('__history_0_mean','validated'),('__history_0_lag0_previous','deferred'),('__history_0_lag1_missing','deferred')]:
   f={'temporal_history':history(lag_columns='auto',lag_max_columns=2),'selected_columns':[name]}
   self.assertEqual(llm.preflight_candidate_columns(recipe(f),profile())['status'],status)
  with self.assertRaisesRegex(ValueError,'Unknown requested'):
   llm.preflight_candidate_columns(recipe({'temporal_history':history(lag_columns='auto',lag_max_columns=2),'selected_columns':['__history_0_lag2_missing']}),profile())

 def test_shared_allocator_preserves_old_synthetic_encoder_outputs_and_collisions(self):
  frame=pd.DataFrame({'time':np.repeat([1.,2.,3.],6),'a':['a']*18,'b':['b','c']*9,
      'c':['c']*18,'x':np.arange(18,dtype=float),'y':np.arange(18,dtype=float)**2,
      '__history_0_mean':np.arange(18),'__history_0_mean_':np.arange(18),
      '__history_1_lag0_previous':np.arange(18)})
  labels=np.arange(18,dtype=float)+1
  for lag in [[],['x'],['x','y'],'auto']:
   for keys in [[['a','b']],[['a','b'],['a','b'],['a','c']]]:
    for options in [{},{'include_time_gap':True,'include_target_trend':True}]:
     config={'time_column':'time','keys':keys,'lag_columns':lag,'lag_max_columns':2,**options}
     previous=old_encoder.TemporalHistoryEncoder(config);current=sf.TemporalHistoryEncoder(config)
     expected=previous.fit_transform(frame,labels);actual=current.fit_transform(frame,labels)
     pd.testing.assert_frame_equal(expected,actual,check_exact=True)
     self.assertEqual([g.feature_names for g in previous.groups_],[g.feature_names for g in current.groups_])
     pd.testing.assert_frame_equal(previous.transform(frame),current.transform(frame),check_exact=True)
  self.assertEqual(candidates.temporal_history_feature_names(frame.columns,1,0)[0]['mean'],'__history_0_mean__')

 def test_shared_allocator_source_and_model_math_unchanged(self):
  current=HERE/'src';before=ROOT/'versions/v41_rev18_citation_scope/src'
  self.assertEqual([p.name for p in sorted(current.glob('*.py')) if p.read_bytes()!=(before/p.name).read_bytes()],['frankenml_candidates.py','frankenml_llm.py','frankenml_supervised_features.py'])
  def funcs(path):return {n.name:ast.dump(n,include_attributes=False) for n in ast.walk(ast.parse(path.read_text())) if isinstance(n,(ast.FunctionDef,ast.AsyncFunctionDef))}
  a,b=funcs(before/'frankenml_supervised_features.py'),funcs(current/'frankenml_supervised_features.py')
  self.assertEqual({n for n in a if a[n]!=b[n]},{'fit'})
  self.assertEqual((before/'frankenml_models.py').read_bytes(),(current/'frankenml_models.py').read_bytes())
  for name in ['transform','fit_transform','prediction_baseline']:self.assertEqual(a[name],b[name])
  self.assertIn('temporal_history_feature_names',ast.get_source_segment((current/'frankenml_supervised_features.py').read_text(),next(n for n in ast.walk(ast.parse((current/'frankenml_supervised_features.py').read_text())) if isinstance(n,ast.FunctionDef) and n.name=='fit')))

if __name__=='__main__':unittest.main(verbosity=2)
