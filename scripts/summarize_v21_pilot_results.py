#!/usr/bin/env python3
"""Combine published quick18, separate LAMA4 and posthoc audit JSON only.

Never opens data, predictions, evaluator arrays, models or event JSONL. Verifies
saved JSON/hash chains rather than replaying the executor or recomputing scores.
Missing/inconsistent publications fail closed; no partial-quality report.
"""
from __future__ import annotations
import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import re

CASES=('original_regression','original_classification_shift','banknote_authentication','grid_stability')
CORE=('optuna_llm','optuna_offline','flaml','lightautoml')
OLD='previous_v19rev1_offline'
REPAIRS={'banknote_authentication':'research_evidence_integrity','grid_stability':'llm_evidence_integrity'}
LIMITS=[
    'One seed and one outer split; 300-second pilot, not the 177-minute experiment. No statistical significance, global SOTA or Boosters score claim.',
    'Original18 failures are immutable. Four compatibility LAMA attempts and two posthoc technical audit corrections are separate analyses, not replacements.',
    'LAMA remains the restricted official tree assembly trained on the primary fit partition only, without a full-data refit. Its trial ceiling is per tuned algorithm, not a shared count of physical fits.',
    'V19 controls use an older policy and may have different inner partitions and internal memory hints; their comparison is diagnostic.',
    'The ZIP is evaluated under the recorded environment/policy overrides. Results do not establish the unchanged ZIP default policy or a competition submission score.',
    'Optuna availability, TPESampler configuration or ask counts do not prove sampling after the startup phase. Missing phase evidence remains unknown.',
    'A real LLM response, trained proposal and selected ancestry are separate observations. Ancestry or a paired win alone does not establish a causal contribution.',
    'Original task holdouts were previously exposed. The two pilot holdouts are reused in the compatibility and posthoc audit analyses; these are not newly untouched evaluations.',
    'Reads saved JSON only. It verifies plan/receipt/evidence/publication/audit hash chains, not raw prediction bytes, event JSONL, datasets, runtime binaries or replayed model scores.',
    'No averaging across metric scales. Min/max and signed per-case differences use published metrics only. Runtime source/native seals exclude bytecode caches.',
]


def require(ok,message):
    if not ok:raise ValueError(message)


def load(path,sources):
    path=Path(path)
    require(path.suffix=='.json' and not path.is_symlink(),'Only ordinary saved JSON is permitted')
    raw=path.read_bytes();value=json.loads(raw)
    require(isinstance(value,dict),'Saved JSON must be an object')
    sources[str(path.resolve())]=hashlib.sha256(raw).hexdigest()
    return value


def digest(path,sources):return sources[str(Path(path).resolve())]
def finite(v):return type(v) in (int,float) and math.isfinite(v)
def clean(value):
    text=re.sub(r'\b(?:oc_sk_|sk-)[A-Za-z0-9_-]+','[REDACTED]',str(value))
    return re.sub(r'(?i)(bearer\s+)[^\s,;]+',r'\1[REDACTED]',text)[:1000]
def stamp(text):
    result=datetime.fromisoformat(text)
    require(result.utcoffset() is not None,'Timestamps require an explicit timezone')
    return result

def job_id(job):return job['arm']+'/'+job['case']


def plans(primary,compat,sources):
    pp=primary/'comparison_plan.json';cp=compat/'followup_plan.json'
    p=load(pp,sources);c=load(cp,sources)
    expected={(name,arm) for name in CASES for arm in CORE}|{(name,OLD) for name in CASES[:2]}
    require(p.get('profile')=='quick' and p.get('scope')=='quick' and p.get('attempt_count')==18
        and len(p.get('schedule',[]))==18
        and {(j.get('case'),j.get('arm')) for j in p['schedule']}==expected,'Expected exact original18 quick schedule')
    require(c.get('attempt_count')==4 and len(c.get('schedule',[]))==4
        and {(j.get('case'),j.get('arm')) for j in c['schedule']}=={(name,'lightautoml') for name in CASES},'Expected all four compatibility attempts')
    require(Path(c['parent_protocol']).resolve()==pp and c.get('parent_protocol_sha256')==digest(pp,sources),'Compatibility parent plan mismatch')
    require(c.get('settings')==p.get('settings') and c.get('cases')==p.get('cases')
        and c.get('archives')==p.get('archives') and c.get('runtime_seal')==p.get('runtime_seal')
        and c.get('deps_path')==p.get('deps_path'),'Compatibility inputs/settings/runtime differ')
    require(all(p['settings'].get(k)==v for k,v in {'seconds':300,'threads':8,'memory_mb':32768,'trials':200,'seed':20261028}.items()),'Unexpected pilot resource settings')
    for job in c['schedule']:
        original=next(j for j in p['schedule'] if (j['case'],j['arm'])==(job['case'],job['arm']))
        require(all(job.get(k)==original.get(k) for k in ('seed','cpus')),'Compatibility assigned seed/CPU pool changed')
    require(set(p.get('cases',{}))==set(CASES),'Expected four sealed cases')
    return pp,p,cp,c


def receipts(path,plan,sources):
    rows={}
    for job in plan['schedule']:
        key=job_id(job);directory=path.parent/'runs'/key;rp=directory/'harness_receipt.json'
        r=load(rp,sources);checks=r.get('checks')
        require(r.get('completed') is True and r.get('job')==job and r.get('plan_sha256')==digest(path,sources)
            and r.get('outer_labels_opened') is False and r.get('retry_or_fallback') is False
            and isinstance(checks,dict) and checks and all(type(v) is bool for v in checks.values())
            and r.get('passed') is all(checks.values()),'Invalid completion receipt: '+key)
        stamp(r['completed_utc'])
        ep=directory/'evidence.json';e=load(ep,sources)
        require(r.get('artifact_sha256',{}).get('evidence.json')==digest(ep,sources),'Receipt-bound evidence changed: '+key)
        prediction=Path(r['prediction_path']).resolve() if r.get('prediction_path') else None
        if prediction:
            require(prediction.is_relative_to(directory.resolve()),'Unsafe saved prediction path')
            if r.get('prediction_sha256') is not None:
                require(r.get('artifact_sha256',{}).get(str(prediction.relative_to(directory.resolve())))==r['prediction_sha256'],'Prediction SHA not bound by receipt')
        rows[key]={'receipt':r,'evidence':e,'receipt_sha256':digest(rp,sources),'evidence_sha256':digest(ep,sources),
                   'receipt_path':str(rp),'evidence_path':str(ep)}
    require(len(rows)==plan['attempt_count'],'Duplicate/missing attempts')
    return rows


def publication(path,plan,rows,sources,*,primary,latest):
    start=load(path.parent/'evaluation_started.json',sources)
    flag='all_cohort_attempts_completed_before_labels' if primary else 'all_four_attempts_completed_before_labels'
    require(start.get('plan_sha256')==digest(path,sources) and start.get(flag) is True
        and start.get('receipt_sha256')=={k:r['receipt_sha256'] for k,r in rows.items()},'Evaluation receipt hash chain mismatch')
    require(stamp(start['started_utc'])>=latest,'Outer publication preceded all22 completion')
    comp=load(path.parent/'comparison.json',sources)
    require(comp.get('plan_sha256')==digest(path,sources) and comp.get(flag) is True
        and comp.get('attempt_count')==len(rows) and comp.get('settings')==plan['settings'],'Published comparison plan/count mismatch')
    cases=comp.get('cases',[])
    require(len(cases)==4 and {r.get('case') for r in cases}==set(CASES),'Published case set differs')
    published={}
    for case in cases:
        name=case['case'];meta=plan['cases'][name]['metadata'];metric=meta['metric']
        require(metric in {'rmse','macro_f1'} and case.get('metric')==metric,'Metric differs from frozen case')
        values=case['arms'] if primary else {'lightautoml':case}
        for arm,value in values.items():
            key=arm+'/'+name;require(key in rows,'Unexpected published arm')
            r=rows[key]
            require(value.get('receipt_sha256')==r['receipt_sha256']
                and value.get('prediction_sha256')==r['receipt']['prediction_sha256']
                and value.get('passed_pre_outer') is r['receipt']['passed'],'Published result provenance mismatch: '+key)
            require(type(value.get('passed')) is bool,'Published pass status must be Boolean')
            if value['passed']:
                require(r['receipt']['passed'] and finite(value.get('outer_metrics',{}).get(metric)),'Invalid successful published metric')
            published[key]=value
    require(set(published)==set(rows),'Published arm set incomplete')
    return comp,published,start


def supplements(root,pp,p,cp,c,groups,published,sources,latest):
    sp=root/'supplement_plan.json';s=load(sp,sources)
    require(Path(s['primary_plan']).resolve()==pp and Path(s['compat_plan']).resolve()==cp
        and s.get('primary_plan_sha256')==digest(pp,sources) and s.get('compat_plan_sha256')==digest(cp,sources),
        'Supplement original/compat plan mismatch')
    require(s.get('required_completed_attempts')==22 and s.get('models_retrained') is False
        and s.get('original_receipts_or_comparison_replaced') is False and s.get('frozen_before_any_outer_evaluation') is True
        and set(s.get('targets',{}))==set(REPAIRS),'Supplement scope/targets invalid')
    start=load(root/'supplement_evaluation_started.json',sources)
    require(start.get('plan_sha256')==digest(sp,sources) and start.get('all22_completed_before_supplement') is True
        and start.get('receipt_sha256')==[{k:r['receipt_sha256'] for k,r in group.items()} for group in groups]
        and stamp(start['started_utc'])>=latest,'Supplement barrier/hash chain mismatch')
    result=load(root/'supplement_comparison.json',sources)
    require(result.get('plan_sha256')==digest(sp,sources) and result.get('posthoc_technical_repair') is True
        and result.get('original_primary_failures_unchanged') is True and result.get('model_or_prediction_changes') is False
        and result.get('primary_comparison_sha256')==digest(pp.parent/'comparison.json',sources)
        and result.get('compat_comparison_sha256')==digest(cp.parent/'comparison.json',sources),'Supplement published comparison hash chain mismatch')
    rows=result.get('cases',[])
    require(len(rows)==2 and {r.get('case') for r in rows}==set(REPAIRS),'Supplement results missing/duplicated')
    output={}
    for row in rows:
        name=row['case'];target=s['targets'][name];live=groups[0]['optuna_llm/'+name];off=groups[0]['optuna_offline/'+name]
        original=published['optuna_llm/'+name];offline=published['optuna_offline/'+name]
        require(target.get('case')==p['cases'][name] and target.get('original_failed_check')==REPAIRS[name]
            and [k for k,v in live['receipt']['checks'].items() if not v]==[REPAIRS[name]]
            and live['receipt']['passed'] is False and off['receipt']['passed'] is True,'Supplement may repair only its sole named audit failure')
        for arm,bound in (('optuna_llm',live),('optuna_offline',off)):
            require(target['receipts'].get(arm)=={k:bound[k] for k in ('receipt_path','receipt_sha256','evidence_path','evidence_sha256')},'Supplement paired receipt mismatch')
        auditpath=Path(target['audit_path'])
        require(auditpath.resolve().parent==root,'Supplement audit outside its directory')
        audit=load(auditpath,sources)
        require(digest(auditpath,sources)==target.get('audit_sha256')==row.get('audit_sha256')
            and audit.get('original_receipt_sha256')==live['receipt_sha256']
            and audit.get('original_evidence_sha256')==live['evidence_sha256']
            and audit.get('passed') is True and audit.get('research_audit',{}).get('passed') is True
            and audit.get('llm_audit',{}).get('passed') is True and audit.get('models_or_api_called') is False
            and audit.get('outer_labels_or_predictions_read') is False and audit.get('original_passed') is False
            and audit.get('supplement_is_posthoc_technical_repair') is True,'Invalid saved corrected audit')
        require(audit.get('original_failed_checks')==[REPAIRS[name]]
            and audit.get('original_research_audit')==live['evidence'].get('research_audit')
            and audit.get('original_llm_audit')==live['evidence'].get('llm_audit'),'Corrected audit original evidence mismatch')
        for input_path,input_sha in audit.get('input_json_sha256',{}).items():
            input_path=Path(input_path).resolve();directory=Path(live['receipt_path']).parent.resolve()
            require(input_path.is_relative_to(directory),'Unsafe audit-input path')
            require(live['receipt']['artifact_sha256'].get(str(input_path.relative_to(directory)))==input_sha,'Audit inputs not bound to original receipt')
        require(row.get('metric')==p['cases'][name]['metadata']['metric'] and row.get('original_primary_passed') is False
            and row.get('prediction_sha256')==target.get('prediction_sha256')==live['receipt']['prediction_sha256']
            and original['passed'] is False and not original.get('outer_metrics') and offline['passed'] is True,'Supplement prediction/original status mismatch')
        require(type(row.get('supplement_passed')) is bool,'Supplement status must be Boolean')
        if row['supplement_passed']:
            require(row.get('error') is None and finite(row.get('outer_metrics',{}).get(row['metric'])),'Supplement success has no finite metric')
            if target.get('mode')=='copy_identical_prediction':
                require(live['receipt']['prediction_sha256']==off['receipt']['prediction_sha256']
                    and row['outer_metrics']==offline['outer_metrics'] and row.get('derivation')=='derived_by_identical_prediction_bytes'
                    and row.get('outer_labels_read') is False and row.get('prediction_files_read') is False,'Copied metric lacks identical prediction provenance')
            else:
                require(target.get('mode')=='score_existing_prediction_once' and row.get('derivation')=='same_existing_prediction_scored_once_after_full_corrected_audit'
                    and row.get('outer_labels_read') is True,'Unexpected supplementary score derivation')
        output[name]={'published':row,'audit':audit,'audit_sha256':target['audit_sha256']}
    return output


def activity(saved):
    e,r=saved['evidence'],saved['receipt'];a=e.get('activity') or {};usage=a.get('llm_usage') or {}
    audit=e.get('llm_audit') or {};provenance=a.get('selected_llm_provenance') or {};tuning=a.get('parameter_tuning') or {}
    return {'execution_wall_seconds':r.get('resource_usage',{}).get('supervised_wall_seconds'),
        'wall_seconds_including_audit':r.get('wall_seconds_including_audit'),
        'primary_attempts':a.get('primary_attempts'),'primary_successful':a.get('primary_successful'),
        'refits_attempted':a.get('refits',a.get('refit_invocations')),'refits_successful':a.get('refits_successful'),
        'full_refit_complete':r['checks'].get('full_refit_complete',a.get('full_refit')),
        'assigned_live':a.get('assigned_live'),'effective_live':a.get('effective_live'),
        'effective_llm_disabled_reason':a.get('effective_llm_disabled_reason'),
        'provider_success_observed':a.get('provider_success_observed'),'treatment_received':a.get('treatment_received'),
        'api_attempts':usage.get('calls_attempted',usage.get('calls')),'http_successes':usage.get('http_successful_calls'),
        'valid_responses':usage.get('successful_calls'),'audited_real_responses':audit.get('real_responses'),
        'trained_llm_trials':audit.get('trained_llm_trials'),
        'prompt_tokens_observed':usage.get('prompt_tokens_observed'),
        'completion_tokens_observed':usage.get('completion_tokens_observed'),
        'calls_without_complete_usage':usage.get('calls_without_complete_usage'),
        'output_budget_charged':usage.get('output_budget_charged'),
        'llm_wall_seconds':usage.get('wall_seconds'),
        'proposals_accepted':usage.get('proposals_accepted'),
        'feature_codes_accepted':usage.get('feature_codes_accepted'),
        'feature_codes_rejected':usage.get('feature_codes_rejected'),
        'selected_llm_weights':{k:provenance.get(k) for k in ('direct_llm_weight','any_llm_provenance_weight','verified_llm_code_weight')},
        'optuna':{k:tuning.get(k) for k in ('optimizer','sampler','asked','observed','warm_started','startup_random_trials_per_study','study_count','last_status')},
        'optuna_sampling_after_startup_proven':None,
        'secondary_fits':a.get('secondary_fits'),'comparison_limitations':a.get('full_refit_limitation')}


def metric_row(result,saved,metric,source):
    failure=saved['receipt'].get('backend_failure') or saved['evidence'].get('backend_failure') or (saved['evidence'].get('backend_result') or {}).get('failure') or {}
    return {'source':source,'technical_passed':saved['receipt']['passed'],'quality_passed':result['passed'],
        'metric_value':result.get('outer_metrics',{}).get(metric) if result['passed'] else None,
        'failed_checks':[k for k,v in saved['receipt']['checks'].items() if not v],
        'failure':clean(saved['receipt']['error']) if saved['receipt'].get('error') else None,
        'backend_failure':{k:clean(failure[k]) for k in ('stage','type','message') if k in failure},
        'evaluation_error':clean(result['error']) if result.get('error') else None,
        'activity':activity(saved),'receipt_sha256':saved['receipt_sha256']}


def delta(live,off,metric,provider_required=False):
    if not live['quality_passed'] or not off['quality_passed']:
        return {'available':False,'quality_gain':None,'outcome':'unavailable_due_to_failed_attempt'}
    if provider_required and live['activity'].get('provider_success_observed') is not True:
        return {'available':False,'quality_gain':None,'outcome':'unavailable_without_llm_response'}
    gain=(1 if metric=='macro_f1' else -1)*(live['metric_value']-off['metric_value'])
    return {'available':True,'quality_gain':gain,'outcome':'win' if gain>0 else 'loss' if gain<0 else 'tie',
        'provider_success_observed':live['activity'].get('provider_success_observed'),
        'treatment_received':live['activity'].get('treatment_received')}


def extrema(arms,metric):
    values={key:row['metric_value'] for key,row in arms.items() if row['quality_passed']}
    if not values:return {'minimum':None,'maximum':None,'best_arms':[],'worst_arms':[]}
    low,high=min(values.values()),max(values.values());best=high if metric=='macro_f1' else low;worst=low if metric=='macro_f1' else high
    return {'minimum':low,'maximum':high,'best_arms':[k for k,v in values.items() if v==best],
        'worst_arms':[k for k,v in values.items() if v==worst],'available_arms':list(values)}


def summarize(primary_root,compat_root,supplement_root):
    primary,compat,supplement=(Path(p).resolve() for p in (primary_root,compat_root,supplement_root));sources={}
    pp,p,cp,c=plans(primary,compat,sources)
    groups=[receipts(pp,p,sources),receipts(cp,c,sources)]
    require(sum(map(len,groups))==22,'All22 completion barrier missing')
    latest=max(stamp(r['receipt']['completed_utc']) for group in groups for r in group.values())
    _,pub,_=publication(pp,p,groups[0],sources,primary=True,latest=latest)
    _,corrected_lama,_=publication(cp,c,groups[1],sources,primary=False,latest=latest)
    repairs=supplements(supplement,pp,p,cp,c,groups,pub,sources,latest)
    cases=[]
    for name in CASES:
        metric=p['cases'][name]['metadata']['metric'];arms=(*CORE,*((OLD,) if name in CASES[:2] else ()))
        original={arm:metric_row(pub[arm+'/'+name],groups[0][arm+'/'+name],metric,'original18') for arm in arms}
        lama=metric_row(corrected_lama['lightautoml/'+name],groups[1]['lightautoml/'+name],metric,'separate_lama_compatibility4')
        live=original['optuna_llm'];correction=None
        if name in repairs:
            repair=repairs[name];row=repair['published'];audit=repair['audit']['llm_audit']
            correction={'source':'posthoc_technical_audit_without_retraining','original_technical_passed':False,
                'corrected_technical_passed':True,'quality_passed':row['supplement_passed'],
                'metric_value':row['outer_metrics'].get(metric) if row['supplement_passed'] else None,
                'derivation':row.get('derivation'),'audit_sha256':repair['audit_sha256'],
                'original_failed_checks':live['failed_checks'],'model_or_prediction_changes':False,
                'evaluation_error':clean(row['error']) if row.get('error') else None,
                'activity':{**live['activity'],'provider_success_observed':audit.get('provider_success_observed'),
                    'treatment_received':audit.get('treatment_received'),'audited_real_responses':audit.get('real_responses'),
                    'trained_llm_trials':audit.get('trained_llm_trials')}}
            live=correction
        table={'current_llm':live,'current_offline':original['optuna_offline'],'flaml':original['flaml'],'lightautoml_compat':lama}
        if OLD in original:table[OLD]=original[OLD]
        cases.append({'case':name,'metric':metric,'direction':'minimize' if metric=='rmse' else 'maximize',
            'original18':original,'lightautoml_compatibility4':lama,'posthoc_llm_audit':correction,'table':table,
            'original_llm_vs_offline':delta(original['optuna_llm'],original['optuna_offline'],metric,True),
            'reported_llm_vs_offline':delta(live,original['optuna_offline'],metric,True),
            'reported_assigned_live_vs_offline':delta(live,original['optuna_offline'],metric),
            'original_metric_range':extrema(original,metric),'reported_metric_range':extrema(table,metric)})
    return {'schema_version':1,'created_utc':datetime.now(timezone.utc).isoformat(),'status':'PUBLISHED_JSON_VERIFIED',
        'all22_attempts_completed':True,'quality_recomputed':False,'models_or_api_called':False,
        'original_attempts':18,'original_technical_passed':sum(r['receipt']['passed'] for r in groups[0].values()),
        'original_technical_failed':sum(not r['receipt']['passed'] for r in groups[0].values()),
        'compatibility_attempts':4,'compatibility_technical_passed':sum(r['receipt']['passed'] for r in groups[1].values()),
        'compatibility_technical_failed':sum(not r['receipt']['passed'] for r in groups[1].values()),
        'posthoc_audit_corrections':len(repairs),'original_failures_replaced':False,
        'settings':p['settings'],'archives':p.get('archives'),'runtime_seal':p.get('runtime_seal'),
        'execution_policy':{'current_agent':p.get('current_agent_policy'),'previous_agent':p.get('previous_control_policy'),
            'profile':p.get('profile'),'archive_defaults_tested':False,'environment_overrides_required':True},
        'cases':cases,'sources_sha256':sources,'limitations':LIMITS}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('primary-root','compat-root','supplement-root','output'):parser.add_argument('--'+name,type=Path,required=True)
    args=parser.parse_args();result=summarize(args.primary_root,args.compat_root,args.supplement_root)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with args.output.open('x') as stream:json.dump(result,stream,indent=2,sort_keys=True,allow_nan=False);stream.write('\n')
    print(json.dumps({'output':str(args.output.resolve()),'original_pass_fail':[result['original_technical_passed'],result['original_technical_failed']],
        'compat_pass_fail':[result['compatibility_technical_passed'],result['compatibility_technical_failed']]}))


if __name__=='__main__':main()
