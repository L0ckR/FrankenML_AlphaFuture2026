"""Reuse completed model-rev18 proofs; no new API, fit or constructor."""
import ast
import hashlib
import importlib.util
from pathlib import Path
import zipfile
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'experiments/v41_rev14_three_hour_20261026'
PREVIOUS=ROOT/'experiments/v41_rev13_three_hour_20261026'
VALIDATION=ROOT/'versions/v41_rev18_citation_scope/validation'
CANDIDATE='eab3991f212c0cf759975c23f1dcaae6c7996002022baddb94d40b303502035e'
ARCHIVE=ROOT/'submissions/frankenml_solution_v41_rev18_citation_scope_candidate_flat.zip'
OLD_RUNNER_SHA='404c105f84693724ad11811a98a4bb74a530e3103860f45b9f04ee05ce4b235f'
OLD_PREREQUISITES_SHA='0041ed410d86185dc583fe480465cbe0d44ba85b87ce708033b0593ca16eace9'
PLAN_SHA='349865e591d9c9979ec4919db6e773de5350757e924b3186646e5203b86f881f'
STARTUP_RETIREMENT_SHA='ba623fb86ee901b86e471cef984388f33715687307144fb36e50d3534ab3fc00'
STARTUP_REVIEW_SHA='193bc040f660c5bd9c2f8ee517c940ed20b57125c692e3c12ae24e8e852e7824'
TRANSITION_SHA='f152fa0bfcd822d3c25483e9b7d49d42e43013d3bf78e80cd66e581e60f88237'

def require(value,message):
    if not value:raise ValueError(message)
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def load(name,digest):
    require(isinstance(digest,str) and len(digest)==64,'Source-only draft is pending review; no launch')
    path=ROOT/'scripts'/name;require(sha(path)==digest,'Pinned source changed')
    spec=importlib.util.spec_from_file_location('_rev14_'+path.stem,path);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m

def old_runner():return load('run_v41_rev13_comparison.py',OLD_RUNNER_SHA)
def old_prerequisites():return load('v41_rev13_prerequisites.py',OLD_PREREQUISITES_SHA)
def host_helper():return load('v41_rev14_host_transition.py',TRANSITION_SHA)
def previous_plan():
    r=old_runner();path=PREVIOUS/'comparison_three_hour/comparison_plan.json';require(sha(path)==PLAN_SHA,'Original unfulfilled protocol changed');return r.read(path)
def bounded_evidence():return old_prerequisites().bounded_evidence()

def startup_test_retirement(current):
    r=old_runner();h=host_helper();path=VALIDATION/'startup_handshake_process_retirement_001.json'
    review_path=VALIDATION/'independent_startup_handshake_result_review_002.json'
    require(sha(path)==STARTUP_RETIREMENT_SHA and sha(review_path)==STARTUP_REVIEW_SHA,'Stub retirement or review changed')
    value=r.read(path);review=r.read(review_path)
    require(value['schema']=='v41_rev14_startup_handshake_retirement_v1' and value['status']=='PASS'
        and value['host']=={'boot_id':current['boot_id'],'namespace':current['pid_namespace']}
        and value['identity_count']==len(value['identities'])==10 and value['remaining']==[]
        and value['all_registered_test_actors_retired'] is True and value['no_owned_validation_workers_remaining'] is True
        and value['original_smoke_failure_preserved'] is True and value['production_clock_helper_unchanged'] is True
        and value['fits']==value['api_calls']==value['constructors']==value['process_signals']==value['production_grants_created']==0,
        'Both real OS stub groups must be honestly preserved and retired')
    require(review['schema']=='v41_rev14_independent_startup_handshake_result_review_v2'
        and review['status']=='PASS_STUB_HANDSHAKE_ORIGINAL_TEST_FAILURE_PRESERVED'
        and review['root_retirement']==r.file_record(path) and review['root_retirement_exact_identity_set_matches_independent_checks'] is True
        and review['actual_os_stub_actors_retired']==10 and review['all_twelve_corrected_checks_true'] is True
        and review['original_failure_retained'] is True and review['production_runner_integration_validated'] is False
        and review['model_quality_or_three_hour_execution_claimed'] is False and review['findings']==[],
        'Independent stub review must preserve limits and exact retirement')
    rows=[{k:row[k] for k in ('pid','start_ticks','boot_id','namespace')} for row in value['identities']]
    require(len({h.identity_key(row) for row in rows})==10 and all(h.valid_identity(row,current) for row in rows)
        and not any(h.current_identity_present(row,current) for row in rows),'Stub identity invalid or remains alive')
    records=list(old_prerequisites().nested_records(value))+list(old_prerequisites().nested_records(review))+[r.file_record(path),r.file_record(review_path)]
    proofs={}
    for record in records:
        require(record['path'] not in proofs or proofs[record['path']]==record['sha256'],'Conflicting stub pin')
        if record['path'] not in proofs:r.check_file(record);proofs[record['path']]=record['sha256']
    return rows,proofs


def expected_machine_budget(current):
    h=host_helper();transition=h.expected_transition(current)
    functional,proofs=bounded_evidence();actors,stub_proofs=startup_test_retirement(current)
    require(not ({h.identity_key(x) for x in actors}&{h.identity_key(x) for x in transition['historical_registered_identities']}),'Stub actors overlap old history')
    proof_files={**proofs,**h.PINS,**stub_proofs,str(ROOT/'scripts/v41_rev13_prerequisites.py'):OLD_PREREQUISITES_SHA,
        str(ROOT/'scripts/v41_rev14_host_transition.py'):TRANSITION_SHA}
    return {'schema':'v41_rev14_machine_readiness_v1',**transition['original_clock'],
        'host_namespace':current,'historical_host_namespace':h.OLD_HOST,
        'historical_registered_identities':transition['historical_registered_identities'],
        'historical_machine_budget_file':transition['historical_machine_budget_file'],
        'historical_host_transition':transition['historical_host_transition'],'new_host_transition':transition,
        'registered_processes':[{k:row[k] for k in ('pid','start_ticks')} for row in actors],
        'registered_current_host_identities':actors,'retired_current_boot_count':len(actors),
        'reused_bounded_validation_retired_count':functional['counts']['retired_registered_identities'],
        'unfulfilled_predecessor':transition['historical_protocol'],
        'unfulfilled_predecessor_authorization':transition['last_used_authorization'],
        'unfulfilled_predecessor_deadline_utc':transition['last_used_deadline_utc'],
        'unfulfilled_direct_authorization':transition['unfulfilled_direct_authorization'],
        'prerequisite_files':[{'path':p,'sha256':d} for p,d in sorted(proof_files.items())],
        'new_wave_authorized_by_this_readiness':False,'new_fits':0,'new_api_calls':0,'new_constructors':0,
        'scope':'617 historical identities plus10 retired real OS stub actors. Original failed stub assertion and corrected PASS are distinct; no new model validation.'}

def validate_machine_budget(value,current):
    require(value==expected_machine_budget(current),'Current host readiness or preserved clocks differ');return value

def constructor_equivalence():
    r=old_runner();previous=previous_plan();old=previous['archives']['v41'];new=r.file_record(ARCHIVE)
    require(new['sha256']==old['sha256']==CANDIDATE,'Model archive must be byte-identical')
    r.check_file({k:old[k] for k in ('path','sha256')})
    previous_helper=old_prerequisites();inherited=previous_helper.constructor_equivalence()
    with zipfile.ZipFile(ARCHIVE) as z:
        names=z.namelist();require(len(names)==len(set(names))==58,'Exact flat58 inventory required')
        sources={name:hashlib.sha256(z.read(name)).hexdigest() for name in names}
    require(sources==old['source_files']==inherited['candidate_source_files'],'No model source changes allowed')
    # Same58-module model and exact inherited proof: evaluate the pinned
    # constructor bridge once, then bind each reused file/value explicitly.
    require(previous['contracts_file']==inherited['historical_contracts']
        and previous['preparation']==inherited['historical_preparation']
        and previous['runtime_seal']==inherited['runtime_seal']
        and previous['prior']==previous_helper.previous_plan()['prior'],
        'Inherited contracts, preparation, prior or runtime differs')
    require(r.read(r.check_file(previous['constructor_reuse']))==inherited,'Inherited constructor reuse contents changed')
    r.check_file(previous['contracts_file']);r.check_file(previous['preparation'])

    return {'schema':'v41_rev14_constructor_source_equivalence_v1','status':'PASS_SOURCE_EQUIVALENCE',
        'historical_archive':{k:old[k] for k in ('path','sha256')},'candidate_archive':new,'candidate_source_files':sources,
        'changed_modules':[],'unchanged_modules':58,'historical_contracts':previous['contracts_file'],
        'historical_preparation':previous['preparation'],'previous_constructor_reuse':previous['constructor_reuse'],
        'runtime_seal':previous['runtime_seal'],'inherited_exact_source_equivalence':inherited,
        'scope':'Same model-rev18 archive; only orchestration is repaired. Reuse exact historical constructor partitions.',
        'new_constructors':0,'new_fits':0,'new_api_calls':0}

def validate_constructor_reuse(archives):
    r=old_runner();path=OUT/'constructor_reuse_001.json';value=r.read(path)
    require(value==constructor_equivalence(),'Exact constructor reuse proof changed')
    require(set(archives)=={'v41'} and archives['v41']['sha256']==CANDIDATE
        and archives['v41']['source_files']==value['candidate_source_files']
        and {k:archives['v41'][k] for k in ('path','sha256')}==value['candidate_archive'],'Current archive differs')
    return value
