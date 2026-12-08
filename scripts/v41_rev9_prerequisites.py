"""Read-only source equivalence and current-boot retirement for prepared rev14.

Historical constructors remain historical rev13 receipts. No constructor, fit,
provider call, process signal, authorization or deadline is produced here.
"""
import ast
import copy
import hashlib
import importlib.util
import os
from pathlib import Path
import zipfile

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'experiments/v41_rev9_three_hour_20261025'
PREVIOUS=ROOT/'experiments/v41_rev8_three_hour_20261025'
VALIDATION=ROOT/'versions/v41_rev14_feature_contract/validation'
CANDIDATE='366cd06d1e763c619bafedd35104608f8a9a9237a620aaf760e218bfd935e150'
OLD_RUNNER_SHA='a6727de491333f20c42a0ff7d73876ac974b96b9f15bd04523ee68c73c0a260d'
TRANSITION_SHA='3f5ad6839fc2da7aec5e93b12289a3b276d9e457283511897659e61c41d14e4b'
PLAN_SHA='660cd1ab6cb331be83b7a412f14296e338fb65942624e541d9a962185ba031bd'
FUNCTIONAL_SHA='023c911c1de65a450eff23a8a6f69d2d6b614490aa59eda1889f60500c30f24b'
RETIREMENT_SHA='32983a33f93dfe93184366217ff48131e22f1684dd5b181e83d95397b21f1ea6'
CANCEL_SHA='76102be187dd79b42a2083b89b31a6eb697c9ed71698ac0653bc40cf398ebf8f'

def require(value,message):
    if not value:raise ValueError(message)

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for b in iter(lambda:stream.read(1024**2),b''):h.update(b)
    return h.hexdigest()

def load(name,digest):
    path=ROOT/'scripts'/name
    require(sha(path)==digest,'Pinned metadata helper changed')
    spec=importlib.util.spec_from_file_location('_rev9_'+path.stem,path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module

def old_runner():return load('run_v41_rev8_comparison.py',OLD_RUNNER_SHA)
def host_helper():return load('v41_rev8_host_transition.py',TRANSITION_SHA)

def previous_plan():
    r=old_runner();path=PREVIOUS/'comparison_three_hour/comparison_plan.json'
    require(sha(path)==PLAN_SHA,'Canceled predecessor plan changed')
    return r.read(path)

def nested_records(value):
    if isinstance(value,dict):
        if {'path','sha256'}<=value.keys():yield {k:value[k] for k in ('path','sha256')}
        for child in value.values():yield from nested_records(child)
    elif isinstance(value,list):
        for child in value:yield from nested_records(child)

def bounded_evidence():
    r=old_runner();path=VALIDATION/'functional_validation_001.json'
    require(sha(path)==FUNCTIONAL_SHA,'Exact bounded functional proof changed')
    value=r.read(path)
    require(value['status']=='PASS_BOUNDED_FUNCTIONAL_NOT_FULL_RUN'
        and value['candidate']['sha256']==CANDIDATE
        and value['scope']['outer_data_read'] is False
        and value['scope']['full_three_hour_quality_validated'] is False
        and value['repair']['quality_selection_refit_splits_unchanged'] is True,
        'Functional evidence is not a full-wave or quality result')
    expected={'new_live_MiMo_calls':4,'actual_training_operations':6,'full_TRAIN_refits':2,
        'exact_model_reload_checks':6,'api_retries':0,'timeouts':0,'semantic_rejections':0,
        'mandatory_guards_preserved':19,'bound_process_identities_retired':10}
    require(all(value['validation'].get(k)==v for k,v in expected.items()),'Bounded chain counts changed')
    evidence=list(nested_records(value))
    # The pinned root proof binds the exact stage receipts. Recheck their own
    # direct file bindings without opening any external labels/predictions.
    for record in value['evidence_files']:
        r.check_file(record)
        if Path(record['path']).suffix=='.json':evidence.extend(nested_records(r.read(record['path'])))
    for record in evidence:r.check_file(record)
    return value,{row['path']:row['sha256'] for row in evidence}

def constructor_equivalence():
    r=old_runner();previous=previous_plan();functional,_=bounded_evidence()
    old=previous['archives']['v41'];new=functional['candidate']
    r.check_file({k:old[k] for k in ('path','sha256')});r.check_file(new)
    with zipfile.ZipFile(old['path']) as a,zipfile.ZipFile(new['path']) as b:
        names=a.namelist();require(names==b.namelist() and len(names)==58,'Exact flat source inventory required')
        changed=[name for name in names if a.read(name)!=b.read(name)]
        require(changed==['frankenml_llm.py'],'Only reviewed planner contract may differ')
        def init(source):
            tree=ast.parse(source)
            planner=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='Planner')
            return ast.dump(next(n for n in planner.body if isinstance(n,ast.FunctionDef) and n.name=='__init__'),include_attributes=False)
        require(init(a.read('frankenml_llm.py'))==init(b.read('frankenml_llm.py')),'Planner constructor changed')
        sources={name:hashlib.sha256(b.read(name)).hexdigest() for name in names}
    r.validate_contracts(previous['contracts_file']['path'],previous['archives'],previous['cases'])
    r.validate_preparation(r.read(r.check_file(previous['preparation'])),previous['archives'],previous['prior'],previous['runtime_seal'])
    return {'schema':'v41_rev9_constructor_source_equivalence_v1','status':'PASS_SOURCE_EQUIVALENCE',
        'historical_archive':{k:old[k] for k in ('path','sha256')},'candidate_archive':new,
        'candidate_source_files':sources,'changed_modules':changed,'unchanged_modules':57,
        'planner_constructor_ast_identical':True,'historical_contracts':previous['contracts_file'],
        'historical_preparation':previous['preparation'],'runtime_seal':previous['runtime_seal'],
        'scope':'Reuse exact rev13 constructor splits/settings by source equivalence; these are not fresh rev14 constructors.',
        'new_constructors':0,'new_fits':0,'new_api_calls':0,'source_review':next(row for row in functional['evidence_files']
            if Path(row['path']).name=='independent_source_review_001.json')}

def validate_constructor_reuse(archives):
    r=old_runner();path=OUT/'constructor_reuse_001.json';value=r.read(path)
    require(value==constructor_equivalence(),'Constructor reuse proof changed')
    require(set(archives)=={'v41'} and archives['v41']['sha256']==CANDIDATE
        and archives['v41']['source_files']==value['candidate_source_files']
        and {k:archives['v41'][k] for k in ('path','sha256')}==value['candidate_archive'],
        'Constructor reuse must bind exact new archive')
    return value

def current_identity_present(identity,current):
    h=host_helper();h.assert_current(current)
    require(identity.get('boot_id')==current['boot_id'] and identity.get('namespace')==current['pid_namespace'],
        'Current-boot identity cannot use retired-kernel exemption')
    require(type(identity.get('pid')) is int and identity['pid']>0 and str(identity.get('start_ticks','')).isdigit(),
        'Complete current process identity required')
    p=Path('/proc')/str(identity['pid'])
    try:
        fields=(p/'stat').read_text().rsplit(')',1)[1].split()
        return fields[19]==str(identity['start_ticks']) and os.readlink(p/'ns/pid')==identity['namespace']
    except FileNotFoundError:return False

def expected_machine_budget(current):
    r=old_runner();h=host_helper();h.assert_current(current);previous=previous_plan()
    # Reuse the already reviewed kernel transition verbatim. No old PIDs are
    # read or signaled; same-boot retirements below receive current /proc checks.
    inherited=r.read(r.check_file(previous['machine_budget_file']))
    require(inherited==previous['machine_budget'] and inherited['host_namespace']==current,
        'Exact reviewed predecessor readiness required')
    transition=r.read(r.check_file(inherited['host_transition']))
    require(transition['status']=='PASS_RETIRED_KERNEL_TRANSITION'
        and transition['historical_identity_count']==len(inherited['historical_registered_identities'])==360
        and transition['current_host_namespace']==current and transition['old_host_namespace']==h.OLD_HOST
        and all(h.retired_by_kernel_change(row,current) for row in inherited['historical_registered_identities'])
        and all(inherited[k]==transition['original_clock'][k] for k in h.CLOCK_KEYS),
        'Exact retired-kernel inventory and original clock required')
    cancel_path=PREVIOUS/'independent_cancellation_identity_verified_001.json'
    require(sha(cancel_path)==CANCEL_SHA,'Canceled rev8 retirement proof changed')
    canceled=r.read(cancel_path)
    require(canceled['status']=='PASS_RETIRED' and canceled['checked_identity_count']==14
        and canceled['all_registered_identities_absent'] is True
        and canceled['protocol']==r.file_record(PREVIOUS/'comparison_three_hour/comparison_plan.json')
        and canceled['host_namespace']==current,'Canceled wave must retain its true retirement status')
    for row in canceled['evidence_files']:r.check_file(row)
    r.check_file(previous['user_extension']['record'])
    protocol=PREVIOUS/'comparison_three_hour'
    require(not any((protocol/n).exists() for n in ('all_phase_completed.json','evaluation_started.json','evaluation_completed.json')),
        'Canceled wave must not be completed or evaluated')
    functional,evidence=bounded_evidence();retirement_path=VALIDATION/'root_bounded_process_retirement_001.json'
    require(sha(retirement_path)==RETIREMENT_SHA,'Bounded retirement proof changed')
    retired=r.read(retirement_path)
    require(retired['status']=='PASS' and retired['identity_count']==10 and retired['remaining']==[],
        'Bounded actor and all workers must be retired')
    rows=[row['registered'] for row in canceled['observations']]+retired['identities']
    full=[{k:row[k] for k in ('pid','start_ticks','boot_id','namespace')} for row in rows]
    require(len(full)==len({(row['pid'],row['start_ticks']) for row in full})==24,'All14 canceled and10 bounded identities required')
    require(not any(current_identity_present(row,current) for row in full),'Current registered process remains alive')
    evidence.update({str(cancel_path.resolve()):CANCEL_SHA,str(retirement_path.resolve()):RETIREMENT_SHA,
        str((VALIDATION/'functional_validation_001.json').resolve()):FUNCTIONAL_SHA})
    for row in inherited['prerequisite_files']:evidence[row['path']]=row['sha256']
    return {'schema':'v41_rev9_machine_readiness_v1',**{k:inherited[k] for k in h.CLOCK_KEYS},
        'host_namespace':current,'historical_host_namespace':h.OLD_HOST,
        'historical_registered_identities':inherited['historical_registered_identities'],
        'historical_machine_budget_file':inherited['historical_machine_budget_file'],
        'historical_host_transition':inherited['host_transition'],
        'registered_processes':[{k:row[k] for k in ('pid','start_ticks')} for row in full],
        'registered_current_host_identities':full,'retired_current_boot_count':24,
        'canceled_predecessor':r.file_record(PREVIOUS/'comparison_three_hour/comparison_plan.json'),
        'canceled_predecessor_authorization':previous['user_extension']['record'],
        'canceled_predecessor_deadline_utc':previous['user_extension']['effective_deadline_utc'],
        'prerequisite_files':[{'path':path,'sha256':digest} for path,digest in sorted(evidence.items())],
        'new_wave_authorized_by_this_readiness':False,'new_fits':0,'new_api_calls':0,'new_constructors':0,
        'scope':'Original clocks preserved; old-kernel retirement and current-boot cancellation/validation retirement remain separate.'}

def validate_machine_budget(value,current):
    require(value==expected_machine_budget(current),'Current readiness, retirement or preserved clocks changed')
    return value
