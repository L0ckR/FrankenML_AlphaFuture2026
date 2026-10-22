#!/usr/bin/env python3
"""Supplementary original-classification audit; reads JSON/JSONL only, no agent imports."""
from pathlib import Path
from collections import Counter
import hashlib,json
ROOT=Path(__file__).resolve().parents[2]
OUT=Path(__file__).resolve().parent
files={}
def read(p, default=None):
 p=Path(p).resolve()
 assert p.is_relative_to(ROOT) and p.suffix in ('.json','.jsonl')
 if not p.exists(): return default
 b=p.read_bytes(); files[str(p.relative_to(ROOT))]={'sha256':hashlib.sha256(b).hexdigest(),'bytes':len(b)}
 return [json.loads(x) for x in b.decode().splitlines() if x.strip()] if p.suffix=='.jsonl' else json.loads(b)
def sha(v):return hashlib.sha256(json.dumps(v,sort_keys=True,separators=(',',':'),ensure_ascii=False).encode()).hexdigest()
def code(c):
 if c.get('feature_code'):return hashlib.sha256(c['feature_code'].encode()).hexdigest()
 return c.get('feature_code_sha256')
def ancestry(t,index):
 seen=[]
 while t and t not in seen and t in index:
  seen.append(t);t=index[t].get('candidate',{}).get('parent_id')
 return seen,t
runs={}; raw_trials={}
for arm in ('toolkit_off','toolkit_on'):
 run=ROOT/'arms'/arm/'runs/adaptive/pricerunner_text'
 report=read(run/'task/frankenml_report.json');work=Path(report['run_directory'])
 trials=read(work/'trials.json');raw_trials[arm]=trials;index={t['trial_id']:t for t in trials}
 events=read(work/'events.jsonl');llm=read(work/'llm_events.jsonl');selection=read(work/'selection.json');refits=read(work/'refits.json')
 runtime=read(run/'task/frankenml_runtime.json');result=read(run/'result.json');receipt=read(ROOT/'receipts'/arm/'pricerunner_text/harness_receipt.json')
 research=read(work/'research_results.json',[])
 workers={}
 for directory in ('trials','research_fits','refits'):
  rows=[]
  for p in sorted((work/directory).glob('*/request.json')):
   request=read(p);response=read(p.with_name('result.json'),{})
   rows.append({'id':p.parent.name,'requested':request.get('toolkit_enabled'),'reported':response.get('toolkit_enabled')})
  workers[directory]={'count':len(rows),'all_requested_expected':all(x['requested'] is (arm=='toolkit_on') for x in rows),'all_reported_expected':all(x['reported'] is (arm=='toolkit_on') for x in rows),'rows':rows}
 selected=[]
 for m in selection['members']:
  ids,unresolved=ancestry(m['trial_id'],index)
  selected.append({'trial_id':m['trial_id'],'weight':m['weight'],'direct_origin':index[m['trial_id']]['origin'],'parent_chain':ids,'unresolved':unresolved,'llm_ancestor_ids':[i for i in ids if index[i]['origin']=='llm'],'executable_code_sha256':code(index[m['trial_id']]['candidate'])})
 trialchain=[]
 for t in trials:
  if t['origin']!='llm':continue
  c=t['candidate'];p=index.get(c.get('parent_id'),{})
  trialchain.append({'trial_id':t['trial_id'],'family':c['family'],'parent_id':c.get('parent_id'),'evidence_call':c.get('evidence_audit',{}).get('call'),'score':t['score'],'parent_score':p.get('score'),'utility_delta':t['utility']-p['utility'] if p else None,'effective_parent_diff':t.get('effective_parent_diff'),'hypothesis':c.get('hypothesis'),'code_sha256':code(c),'feature_delta':t.get('metadata',{}).get('feature_delta'),'status':t['status'],'training_completed':t['training_completed']})
 responses=[{k:e.get(k) for k in ('call','purpose','status','exception_type','elapsed_seconds','input_characters','request_sha256','usage_complete')} for e in llm if e.get('event')=='response']
 final_context=next((e['payload'] for e in reversed(llm) if e.get('event')=='request_context' and e.get('purpose')=='review'),None)
 review=read(work/'llm_final_review.json',{})
 fingerprints=Counter(t.get('semantic_fingerprint') for t in trials)
 hist=[{'trial_id':t['trial_id'],'max_features':t['effective_config']['params'].get('max_features'),'type':type(t['effective_config']['params'].get('max_features')).__name__,'status':t['status']} for t in trials if t['candidate']['family']=='histgb']
 runs[arm]={
  'archive_sha256':receipt['archive_sha256'],'plan_sha256':receipt['plan_sha256'],'completed':receipt['completed'],'technical_passed':receipt['passed'],'outer_labels_opened':receipt['outer_labels_opened'],'wall_seconds':result['wall_seconds'],'technical_checks':result['checks'],
  'report_split':report.get('split'),'split_hash':report.get('split_hash'),'training_rows':report.get('training_rows'),'validation_rows':report.get('validation_rows'),
  'primary_records':len(trials),'primary_success':sum(t['status']=='ok' for t in trials),'primary_llm_direct':len(trialchain),'primary_trials_with_executable_code':sum(bool(code(t['candidate'])) for t in trials),'primary_duplicate_semantic_fingerprints':{k:v for k,v in fingerprints.items() if v>1},
  'secondary_physical_fits':workers['research_fits']['count'],'refits':[{k:t.get(k) for k in ('trial_id','status','training_completed','actual_training_rows','actual_validation_rows','refit_completion')} for t in refits],
  'worker_toolkit_flags':workers,'llm_usage':{k:report['llm_usage'].get(k) for k in ('toolkit_enabled','calls_attempted','successful_calls','calls_by_purpose','completion_tokens_observed','output_budget_charged','calls_without_complete_usage','budget_status')},'llm_activity':report['llm_activity'],
  'events_by_type':dict(Counter(e['event'] for e in events)),'llm_degraded':[e for e in events if e['event']=='llm_degraded'],'review_failure_events':[e for e in events if e['event']=='llm_review_failed'],
  'http_responses':responses,'llm_trial_chain':trialchain,
  'research_results':[{'id':r['trial_id'],'tool':r['tool'],'candidate_id':r.get('action',{}).get('trial_id'),'baseline_id':r.get('action',{}).get('baseline_trial_id'),'acceptance_criterion':r.get('acceptance_criterion'),'validation_audit':r.get('diagnostics',{}).get('validation_audit')} for r in research],
  'selected_members':selected,'selected_direct_llm_weight':sum(m['weight'] for m in selected if m['direct_origin']=='llm'),'selected_llm_ancestry_weight':sum(m['weight'] for m in selected if m['llm_ancestor_ids']),'selected_executable_code_weight':sum(m['weight'] for m in selected if m['executable_code_sha256']),
  'refit_guard_events':[e for e in events if e['event']=='refit_publication_rejected'],'histgb_max_features':hist,
  'final_review_status':review.get('status'),'final_review_analysis':review.get('analysis'),'final_review_evidence_audit':review.get('evidence_audit'),
  'final_review_delivered_research_ids':[r.get('trial_id') for r in (final_context or {}).get('research_results',[])],'final_review_delivered_fact_ids':[r.get('fact_id') for r in (final_context or {}).get('observed_facts',[])],
 }

 # Supplemental actual-wire integrity and explicit event ordering.
 contexts=[e for e in llm if e.get('event')=='request_context']
 runs[arm]['payload_hash_checks']=[{'call':e['call'],'purpose':e.get('purpose'),'matches':hashlib.sha256(json.dumps(e['payload'],ensure_ascii=False).encode()).hexdigest()==e.get('payload_sha256'),'payload_sha256':e.get('payload_sha256')} for e in contexts]
 runs[arm]['refit_plan']=read(work/'refit_plan.json',{})
 runs[arm]['selection_details']={k:selection.get(k) for k in ('selection_guard','refit_selection','pre_refit_score','score_scope')}
 runs[arm]['engine_proposal_rejections']=[e for e in events if e.get('event')=='llm_proposals_rejected']
 runs[arm]['structured_proposals']=[]
 for e in llm:
  if e.get('event')=='response' and e.get('status')=='ok':
   try: parsed=json.loads(e.get('response',''))
   except (TypeError,ValueError):continue
   if isinstance(parsed,dict) and parsed.get('candidates'):
    runs[arm]['structured_proposals'].append({'call':e.get('call'),'candidates':parsed['candidates']})
 runs[arm]['materialized_proposals']=[{'candidates':e.get('accepted',[])} for e in llm if e.get('event')=='proposals']
 runs[arm]['research_tool_delivery']=[]
 by_research={r['trial_id']:r for r in research}
 for e in contexts:
  for r in e['payload'].get('research_results',[]):
   if r.get('tool') not in ('inspect_data','inspect_errors'):continue
   original=by_research[r['trial_id']]
   received=r.get('inspection',{})
   def subset(a,b):
    if isinstance(a,dict):return isinstance(b,dict) and all(k in b and subset(v,b[k]) for k,v in a.items() if k not in ('truncated','omitted_features','omitted_details','details_truncated','full_report_sha256'))
    if isinstance(a,list):return isinstance(b,list) and all(any(subset(x,y) for y in b) for x in a)
    return type(a) is type(b) and a==b
   runs[arm]['research_tool_delivery'].append({'call':e['call'],'purpose':e.get('purpose'),'trial_id':r['trial_id'],'received_inspection':received,'received_representation':r.get('representation'),'inspection_matches_saved_subset':subset(received,original.get('inspection',{})),'full_report_hash_matches':received.get('full_report_sha256')==sha(original.get('inspection',{})),'original_feature_count':len(original.get('inspection',{}).get('features',[])),'delivered_feature_count':len(received.get('features',[]))})
 runs[arm]['negative_ablation_later_executions']=[]
 for k,e in enumerate(events):
  if e.get('event')!='research_action_complete':continue
  result=e.get('result',{})
  if result.get('tool')!='ablate_feature_code':continue
  code_sha=code(result.get('candidate_recipe',{}))
  later=[]
  for later_e in events[k+1:]:
   t=index.get(later_e.get('trial_id'),{})
   if later_e.get('event')=='trial_complete' and t and code(t['candidate'])==code_sha:
    later.append({'trial_id':t['trial_id'],'origin':t['origin'],'elapsed_seconds':later_e.get('elapsed_seconds'),'status':t['status'],'code_sha256':code_sha,'feature_applied':t.get('feature_applied')})
  runs[arm]['negative_ablation_later_executions'].append({'research_id':result.get('trial_id'),'research_completed_elapsed_seconds':e.get('elapsed_seconds'),'later_code_trial_completions':later,'chronology_scope':'explicit event order of completion records; not proposal-call inheritance'})


 runs[arm]['family_counts']=dict(Counter(t['candidate']['family'] for t in trials))
 runs[arm]['text_representation']=[{'trial_id':t['trial_id'],'origin':t['origin'],'family':t['candidate']['family'],'feature_config':t['candidate'].get('features',{}),'feature_metadata':t.get('metadata',{}).get('features'),'text_encoding':t.get('metadata',{}).get('text_encoding'),'text_solver':t.get('metadata',{}).get('text_solver'),'row_code_sha256':code(t['candidate'])} for t in trials+refits if t['candidate']['family']=='text_linear' or t['trial_id'] in {m['trial_id'] for m in selected} or t.get('purpose')=='refit']
 runs[arm]['generated_sources']=[{'trial_id':t['trial_id'],'source_sha256':code(t['candidate']),'source':t['candidate']['feature_code']} for t in trials if t['origin']=='llm' and t['candidate'].get('changed_component')=='generated_features' and t['candidate'].get('feature_code')]
 runs[arm]['final_review_failures']=review.get('failures',[])
 runs[arm]['rejection_and_latest_delta_delivery']=[]
 runs[arm]['code_inspection_delivery']=[]
 for e in contexts:
  payload=e['payload'];latest=payload.get('research_memory',{}).get('latest_llm_parent_comparison',{})
  runs[arm]['rejection_and_latest_delta_delivery'].append({'call':e['call'],'purpose':e.get('purpose'),'recent_proposal_rejections':payload.get('recent_proposal_rejections'),'latest_llm_trial_id':latest.get('trial_id'),'latest_llm_parent_id':latest.get('parent_id'),'latest_llm_utility_delta':latest.get('utility_delta'),'direct_research_ids':[r.get('trial_id') for r in payload.get('research_results',[])]})
  for r in payload.get('research_results',[]):
   page=r.get('generated_code')
   if not isinstance(page,dict):continue
   original=by_research.get(r['trial_id'],{}).get('generated_code',{})
   target=by_research.get(r['trial_id'],{}).get('retrieved_trial_id')
   actual_source=index.get(target,{}).get('candidate',{}).get('feature_code')
   runs[arm]['code_inspection_delivery'].append({'call':e['call'],'purpose':e.get('purpose'),'research_id':r['trial_id'],'generated_code':page,'page_equals_saved_result':page==original,'full_code_equals_actual_source':page.get('truncated') is False and page.get('code')==actual_source,'source_sha_matches':bool(actual_source) and hashlib.sha256(actual_source.encode()).hexdigest()==page.get('source_sha256'),'page_sha_matches':hashlib.sha256(page.get('code','').encode()).hexdigest()==page.get('page_sha256')})

a,b=raw_trials.values();prefix=[]
for x,y in zip(a,b):
 equal=x['effective_config']==y['effective_config'] and x['score']==y['score'] and x['split_hash']==y['split_hash']
 if not equal:break
 prefix.append({'trial_id':x['trial_id'],'effective_config_sha256':sha(x['effective_config']),'score':x['score'],'split_hash':x['split_hash']})
result={'schema_version':1,'scope':'inner-only behavior audit of completed v19_rev1 PriceRunner text classification pair','study_status':'pair_completed','outer_evaluation_not_consulted_by_this_audit':True,'audit_reads_outer_or_predictions_or_models':False,'new_api_or_training':False,
 'comparison_plan':{k:v for k,v in read(ROOT/'comparison_plan.json').items() if k in ('archive_sha256','purpose','arms','cases')},'initial_identical_primary_prefix_count':len(prefix),'initial_identical_primary_prefix':prefix,'runs':runs,'evidence_files':files}
(OUT/'case_summary.json').write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
print(json.dumps({'output':str(OUT/'case_summary.json'),'prefix':len(prefix),'arms':{arm:{k:r[k] for k in ('primary_records','primary_llm_direct','primary_trials_with_executable_code','selected_direct_llm_weight','selected_llm_ancestry_weight','selected_executable_code_weight')} for arm,r in runs.items()}},indent=2))
