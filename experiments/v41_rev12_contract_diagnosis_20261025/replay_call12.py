from pathlib import Path
from datetime import datetime,timezone
import copy, hashlib, importlib.util, json, socket
ROOT=Path('/home/lockr/projects/FrankenML_AlphaFuture2026')
RUN=ROOT/'experiments/v41_rev6_three_hour_20261025'
OUT=ROOT/'experiments/v41_rev12_contract_diagnosis_20261025'
ARCHIVE=ROOT/'submissions/frankenml_solution_v41_rev12_singleton_envelope_candidate_flat.zip'
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def rec(path):return {'path':str(path),'sha256':sha(path)}
def denied(*args,**kwargs):raise AssertionError('network forbidden')
socket.socket.connect=denied;socket.create_connection=denied
work=next(RUN.glob('comparison_three_hour/runs/**/original_regression/**/llm_events.jsonl')).parent
log=work/'llm_events.jsonl';events=[json.loads(x) for x in log.read_text().splitlines() if x.strip()]
ctx=next(e for e in events if e.get('event')=='request_context' and e.get('call')==12)
response=next(e for e in events if e.get('event')=='response' and e.get('call')==12)
rows=json.loads((work/'trials.json').read_text());parent=next(r for r in rows if r['trial_id']=='t011_195b92af')
s=importlib.util.spec_from_file_location('_audit',ROOT/'scripts/audit_v41_rev12_tools_v2.py');audit=importlib.util.module_from_spec(s);s.loader.exec_module(audit);audit.verify_dependencies()
checks={};proof={}
with audit.consumer_module().archive_modules(ARCHIVE,audit.ARCHIVE_SHA256['v41']) as (_,planner):
 from frankenml_context import resolve_recipe_override
 from frankenml_candidates import validate_candidate_semantics
 from frankenml_research import validate_evidence_claims
 from frankenml_search import PARAMS
 from frankenml_models import _ALLOWED
 parsed=planner._extract_json(response['response']);values,actions=planner.validate_planner_envelope(parsed);raw=values[0]
 checks['singleton_envelope_valid']=len(values)==1 and not actions
 checks['raw_parent_is_catboost']=parent['candidate']['family']=='catboost' and raw['parent_id']==parent['trial_id']
 canonical,ops=planner.normalize_cleaning_wire_proposal(raw)
 checks['no_wire_relocation_needed']=canonical==raw and ops==[]
 try:resolve_recipe_override(canonical,rows);checks['exact_resolver_rejects']=False
 except ValueError as e:proof['resolver_error']=str(e);checks['exact_resolver_rejects']=str(e)=='Unsupported params controls: residual_loss'
 merged=copy.deepcopy(parent['candidate']);merged.setdefault('params',{}).update(raw['overrides']['params'])
 try:validate_candidate_semantics(merged,task_type='regression',metric='rmse');checks['semantic_guard_independently_rejects']=False
 except ValueError as e:proof['semantic_error']=str(e);checks['semantic_guard_independently_rejects']='only by LightGBM' in str(e)
 checks['catboost_search_and_executor_agree']='residual_loss' not in PARAMS['catboost'] and 'residual_loss' not in _ALLOWED['catboost']
 checks['lightgbm_search_and_executor_agree']='residual_loss' in PARAMS['lightgbm'] and 'residual_loss' in _ALLOWED['lightgbm']
 allows=ctx['payload']['response_constraints']['family_params_allowed_keys']
 checks['delivered_family_allowlist_exact']=set(allows['catboost'])==set(PARAMS['catboost']) and set(allows['lightgbm'])==set(PARAMS['lightgbm'])
 positive=copy.deepcopy(raw);positive['parent_id']='t010_8b4e74a2'
 candidate=resolve_recipe_override(positive,rows);validate_candidate_semantics(candidate,task_type='regression',metric='rmse')
 checks['lightgbm_supported_control_valid']=candidate['family']=='lightgbm' and candidate['params']['residual_loss']=='fair'
 validcat=copy.deepcopy(raw);validcat['overrides']={'params':{'l2_leaf_reg':6.0}}
 candidate=resolve_recipe_override(validcat,rows);validate_candidate_semantics(candidate,task_type='regression',metric='rmse')
 checks['catboost_supported_control_valid']=candidate['family']=='catboost' and candidate['params']['l2_leaf_reg']==6.0
 proof['citation_audit']=validate_evidence_claims(raw,ctx['payload']['observed_facts'],require=True)
 checks['structured_claim_values_grounded']=proof['citation_audit']['passed']
 proof['native_wire_audit']=audit.native_json_wire_audit(events,planner,task=ctx['payload']['task'])
 checks['native_envelope_contract_passed']=proof['native_wire_audit']['passed']
checks['input_proposal_not_mutated']=raw==planner._extract_json(response['response'])['candidates']
result={'schema':'v41_rev12_call12_family_capability_diagnosis_v1','status':'PASS_DIAGNOSIS' if all(checks.values()) else 'FAIL_DIAGNOSIS','created_utc':datetime.now(timezone.utc).isoformat(),'candidate_sha256':sha(ARCHIVE),'source_files':{str(p):sha(p) for p in [ROOT/'versions/v41_rev12_singleton_envelope/src'/n for n in ['frankenml_llm.py','frankenml_context.py','frankenml_candidates.py','frankenml_search.py','frankenml_models.py','frankenml_llm_vocabulary.py']]},'checks':checks,'proof':proof,'call':12,'request_sha256':response['request_sha256'],'response_elapsed_seconds':response['elapsed_seconds'],'raw_response_sha256':hashlib.sha256(response['response'].encode()).hexdigest(),'raw_proposal':raw,'parent':{'trial_id':parent['trial_id'],'family':parent['candidate']['family'],'score':parent['score']},'delivered_catboost_parameter_keys':ctx['payload']['response_constraints']['family_params_allowed_keys']['catboost'],'delivered_lightgbm_parameter_keys':ctx['payload']['response_constraints']['family_params_allowed_keys']['lightgbm'],'finding':'No observed allowlist/executor drift. Unsupported cross-family parameter was correctly rejected before training; the generic catch classified all resolver ValueErrors as feature_request_schema. Current fail-stop policy then faithfully canceled the wave.','critical_review':['Do not add residual_loss to CatBoost allowlist without implementing and independently validating a new objective: current engine uses CatBoost RMSE/MAE and existing semantic guard explicitly rejects this cross-family control.','A unified source-derived capability contract should bind parent_id to family and supported controls/constraints, with positive/negative round-trip tests across families. This is preventative prompt/API work, not a guarantee of sampling compliance.','Typed error codes should distinguish unsupported family capability, wrong wire shape, unknown key/type, and incompatible semantics, without changing current stop policy or accepting any rejected recipe. Simply renaming this event nonfatal would hide this same rejected proposal.','The freeform hypothesis treats a historical whole-recipe gain as causal Fair evidence. Structured numeric citation success does not validate that causal interpretation.'], 'scope':{'api_calls':0,'fits':0,'outer_data_read':False,'source_mutations':False,'quality_or_full_run_qualification_claimed':False},'evidence_files':[rec(log),rec(work/'trials.json'),rec(work/'trials'/parent['trial_id']/'evidence.json'),rec(RUN/'live_tracing/fail_stop_intent.json'),rec(RUN/'live_tracing/fail_stop_retired.json'),rec(Path(__file__))]}
p=OUT/'call12_family_capability_diagnosis_001.json'
with p.open('x') as f:json.dump(result,f,ensure_ascii=False,indent=2,allow_nan=False);f.write('\n')
print(json.dumps({'path':str(p),'sha256':sha(p),'status':result['status'],'checks':checks}))
