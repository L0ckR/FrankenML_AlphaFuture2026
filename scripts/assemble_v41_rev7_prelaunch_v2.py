"""Assemble reviewed metadata only; never authorize, freeze, probe or launch."""
from __future__ import annotations

import argparse
import copy
import importlib.util
import json
import os
from pathlib import Path
import zipfile

ROOT = Path(__file__).resolve().parents[1]
HERE = ROOT / 'scripts'
spec = importlib.util.spec_from_file_location('_rev7_metadata_runner', HERE/'run_v41_rev7_comparison.py')
runner = importlib.util.module_from_spec(spec); spec.loader.exec_module(runner)
OUT = ROOT/'experiments/v41_rev7_three_hour_20261025'
BASE = ROOT/'versions/v41_rev13_parent_contract/validation'


def validation_retirement_identities(actual, retired, namespace):
    """Require every recorded actual actor, worker and observed descendant."""
    require=runner.require
    keys=('pid','start_ticks','boot_id','namespace')
    actual_roots=[actual['actor'],*actual['workers']]
    registered=retired.get('identities')
    require(retired.get('schema')=='v41_rev13_atomic_validation_retirement_v1'
        and retired.get('status')=='PASS' and retired.get('candidate_sha256')==runner.CANDIDATE_SHA256
        and retired.get('no_owned_validation_workers_remaining') is True
        and retired.get('original_task_processes_modified') is False and retired.get('remaining')==[],
        'Exact current validation retirement required')
    require(len(actual_roots)==8 and actual.get('physical_worker_fits')==6
        and isinstance(registered,list) and len(registered)==8,
        'Exact actor, six workers and recorded descendant must be retained')
    def identity(row):
        require(isinstance(row,dict) and all(key in row for key in keys), 'Incomplete full identity')
        require(row['boot_id']==namespace['boot_id'] and row['namespace']==namespace['pid_namespace']
            and runner.valid_process_identity({key:row[key] for key in ('pid','start_ticks')}),
            'Validation host identity differs')
        return tuple(row[key] for key in keys)
    all_keys={identity(row) for row in registered}
    require(len(all_keys)==len(registered) and {identity(row) for row in actual_roots}==all_keys,
        'Recorded validation actor/worker missing or identity duplicated')
    return [{key:row[key] for key in keys} for row in registered]


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--preparation-directory',type=Path,default=OUT/'preparation_002')
    parser.add_argument('--preparation-review',type=Path,required=True)
    parser.add_argument('--constructor-retirement',type=Path,required=True)
    args=parser.parse_args()
    require=runner.require
    preparation_directory=args.preparation_directory.resolve()
    require(preparation_directory.parent==OUT.resolve() and preparation_directory.name=='preparation_002',
        'Only the separately registered second preparation is authoritative')
    require(not runner.USER_EXTENSION_PATH.exists() and not runner.PROTOCOL_OUTPUT.exists(),
        'This assembler must run before a separate authorization or frozen protocol')
    require(not (OUT/'live_tracing').exists(),'No new watcher may have been registered')
    source_contract=OUT/'orchestration_draft_validation_001.json'
    independent=OUT/'independent_orchestration_review_001.json'
    source=runner.read(source_contract); review=runner.read(independent)
    require(source.get('status')=='PASS' and source.get('candidate_sha256')==runner.CANDIDATE_SHA256
        and source.get('api_calls')==source.get('fits')==source.get('launches')==0,
        'Current no-network source contract required')
    require(review.get('status')=='PASS_REVIEW' and review.get('candidate_sha256')==runner.CANDIDATE_SHA256,
        'Independent current orchestration review required')
    for path,digest in source['source_sha256'].items():require(runner.sha(path)==digest,'Source changed')
    for path,digest in review['source_sha256'].items():require(runner.sha(path)==digest,'Reviewed source changed')

    old=runner.load_module('_rev7_prelaunch_metadata_v29',HERE/'run_v29_comparison.py')
    require(runner.sha(HERE/'run_v29_comparison.py')==runner.HELPER_SHA,'Historical metadata helper changed')
    previous,processes,cancellation_evidence=runner.semantic_cancelled_series_evidence(old)
    inherited_path=runner.check_file(previous['machine_budget_file'])
    machine=copy.deepcopy(runner.read(inherited_path))
    require(machine['host_namespace']==old.namespace_identity(),'Actual host namespace differs')

    evidence={}
    def add(record):
        checked={k:record[k] for k in ('path','sha256')}
        runner.check_file(checked)
        if checked['path'] in evidence:require(evidence[checked['path']]==checked['sha256'],'Conflicting sealed path')
        evidence[checked['path']]=checked['sha256']
    def collect(value):
        if isinstance(value,dict):
            if {'path','sha256'}<=value.keys():add(value)
            for child in value.values():collect(child)
        elif isinstance(value,list):
            for child in value:collect(child)
    def include(path):
        record=runner.file_record(path);add(record);value=runner.read(path);collect(value);return record,value

    for record in machine['prerequisite_files']+cancellation_evidence:add(record)
    add(runner.file_record(inherited_path))
    stage_records=copy.deepcopy(runner.VALIDATION_STAGE_PINS)
    for record in stage_records.values():add(record);collect(runner.read(record['path']))
    stage_records['runner_contract'],_=include(source_contract)
    stage_records['independent_review'],_=include(independent)
    functional=BASE/'functional_validation_001.json'
    require(runner.sha(functional)=='c7353d2bbf921efe3a1af83cc5730a7e541c3a976caeb2c21c7981d6e3d45ac6',
        'Root bounded functional report changed')
    include(functional)
    for path in (Path(__file__),HERE/'run_v41_rev7_comparison.py',runner.QUALIFIER_PATH):add(runner.file_record(path))
    incomplete=OUT/'preparation_review_001.json'
    require(runner.sha(incomplete)=='4aa4d23992b27f3bbc527250177af1410db05ccb32f087974d7706a18d7ac140',
        'Historical incomplete first preparation must be preserved')
    _,limited_review=include(incomplete)
    require(limited_review.get('status')=='INCOMPLETE_PROCESS_PROVENANCE',
        'First preparation cannot become authoritative retirement evidence')

    _,preparation=include(preparation_directory/'started.json')
    _,contracts=include(preparation_directory/'contracts.json')
    _,prep_review=include(args.preparation_review)
    _,constructor_retired=include(args.constructor_retirement)
    _,registered_execution=include(OUT/'prepare_registered_002/execution_completed.json')
    require(registered_execution.get('status')=='PASS' and registered_execution.get('candidate_sha256')==runner.CANDIDATE_SHA256
        and registered_execution.get('child_returncode')==0 and registered_execution.get('remaining_owned_children')==[]
        and registered_execution.get('models_fitted')==registered_execution.get('provider_calls')==0
        and registered_execution.get('credentials_passed') is False
        and registered_execution.get('output')==str(preparation_directory)
        and registered_execution.get('wrapper_actor_retirement_requires_independent_check') is True,
        'Registered constructor-only execution required')
    require(preparation.get('models_fitted')==0 and preparation.get('provider_calls')==0
        and preparation.get('outer_labels_read') is False,'Preparation is not credential-free/no-fit')
    require(prep_review.get('status') in {'PASS','PASS_REVIEW'}
        and prep_review.get('candidate_sha256')==runner.CANDIDATE_SHA256
        and prep_review.get('started')==runner.file_record(preparation_directory/'started.json')
        and prep_review.get('contracts')==runner.file_record(preparation_directory/'contracts.json')
        and prep_review.get('retirement')==runner.file_record(args.constructor_retirement),
        'Independent current constructor/partition review incomplete or unbound')

    archive_path=ROOT/'submissions/frankenml_solution_v41_rev13_parent_contract_candidate_flat.zip'
    with zipfile.ZipFile(archive_path) as archive:
        inventory={name:runner.hashlib.sha256(archive.read(name)).hexdigest() for name in archive.namelist()}
    archive={'path':str(archive_path.resolve()),'sha256':runner.sha(archive_path),'source_files':inventory}
    require(archive['sha256']==runner.CANDIDATE_SHA256,'Candidate changed')
    require(preparation.get('archives',{}).get('v41')==archive,'Prepared archive differs')
    runner.validate_preparation(preparation,{'v41':archive},previous['prior'],previous['runtime_seal'])
    # Validate constructor partitions without reading training or external labels.
    runner.validate_contracts(preparation_directory/'contracts.json',{'v41':archive},previous['cases'])

    actual=runner.read(stage_records['fresh_execution_contract']['path'])
    retired=runner.read(stage_records['fresh_execution_retirement']['path'])
    require(retired.get('summary_sha256')==stage_records['fresh_execution_contract']['sha256']
        and retired.get('no_owned_validation_workers_remaining') is True and retired.get('remaining')==[],
        'Bounded actual validation retirement incomplete')
    full_extra=validation_retirement_identities(actual,retired,machine['host_namespace'])
    actual_identity_count=len(full_extra)
    # Constructor retirement producer is explicit. Accept only an affirmative
    # terminal record with full registered identities; never infer missing IDs.
    require(constructor_retired.get('status') in {'PASS','retired'}
        and constructor_retired.get('candidate_sha256')==runner.CANDIDATE_SHA256
        and constructor_retired.get('remaining')==[]
        and constructor_retired.get('no_owned_validation_workers_remaining') is True,
        'Constructor actor/worker retirement incomplete')
    constructor_identities=constructor_retired.get('identities')
    require(isinstance(constructor_identities,list) and constructor_identities,'Constructor identities missing')
    expected_constructor=[registered_execution['actor'],*registered_execution['owned_identities']]
    identity_keys=('pid','start_ticks','boot_id','namespace')
    require({tuple(row.get(k) for k in identity_keys) for row in constructor_identities}
        =={tuple(row.get(k) for k in identity_keys) for row in expected_constructor}
        and len(constructor_identities)==len(expected_constructor),
        'Independent retirement must cover wrapper actor and every observed constructor descendant')
    full_extra.extend(constructor_identities)
    for row in full_extra:
        identity={k:row[k] for k in ('pid','start_ticks')}
        require(row.get('boot_id')==machine['host_namespace']['boot_id']
            and row.get('namespace')==machine['host_namespace']['pid_namespace']
            and runner.valid_process_identity(identity),'Invalid validation host identity')
        if identity not in processes:processes.append(identity)
    for row in machine['registered_processes']:
        if row not in processes:processes.append(row)
    observations=[]
    for row in processes:
        require(runner.valid_process_identity(row),'Invalid registered identity')
        current=old.legacy().process_identity(row['pid'])
        require(current!=row,'Registered process is still active')
        observations.append({'registered_identity':row,'current_observation':current,'registered_identity_present':False})
    hostproof={'schema':'v41_rev7_prelaunch_retirement_observation_v1','status':'PASS','created_utc':runner.utc(),
        'host_namespace':old.namespace_identity(),'checked_identity_count':len(processes),'observations':observations,
        'bounded_actual_identity_count':actual_identity_count,'constructor_identity_count':len(constructor_identities),
        'all_registered_identities_retired':True,'original_task_processes_modified':False,
        'api_calls':0,'fits':0,'signals':0,'external_data_read':False}
    hostpath=OUT/'prelaunch_retirement_observation_001.json';runner.write_new(hostpath,hostproof);add(runner.file_record(hostpath))
    machine.update(registered_processes=processes,prerequisite_files=[{'path':p,'sha256':h} for p,h in sorted(evidence.items())],
        prepared_utc=runner.utc(),current_source_contract=stage_records['source_contract'],
        current_orchestration_contract=stage_records['runner_contract'],
        current_constructor_retirement=runner.file_record(args.constructor_retirement),
        current_retirement_observation=runner.file_record(hostpath),
        scope='Original machine start/deadline and prior cancellation history preserved literally. Exact cancelled rev6 owned tree/watcher, all eight bounded rev13 validation identities and credential-free constructors are retired. This is metadata readiness only; no new authorization, time window, protocol, probe or launch is created.')
    machine_path=OUT/'machine_readiness_final.json';runner.write_new(machine_path,machine)
    require(runner.machine_budget(machine_path,old)==machine,'Machine metadata closure differs')
    add(runner.file_record(machine_path))
    manifest={'schema':'v41_rev7_prelaunch_stage_validation_v1','candidate_sha256':archive['sha256'],
        'source_sha256':inventory,'quality_claim':False,'full_run_qualified':False,
        'current_revision_live_calls':4,'physical_worker_fits':6,'full_refit_workers':2,'external_data_read':False,
        'checks':{key:True for key in stage_records},**stage_records,
        'evidence_files':[{'path':p,'sha256':h} for p,h in sorted(evidence.items())],
        'authorization_record':None,'frozen_protocol':None,'full_run_launch_ready':False,
        'scope':'Complete reviewable preparation metadata. Functional bounded PASS does not imply all-window quality or three-hour qualification. Authorization and any new fixed time window remain separate pending decisions.'}
    manifest_path=OUT/'prelaunch_checks.json';runner.write_new(manifest_path,manifest)
    require(runner.validation_record(manifest_path,archive)==runner.file_record(manifest_path),'Validation metadata closure differs')
    result={'schema':'v41_rev7_prelaunch_assembly_result_v1','status':'PASS_METADATA_PENDING_AUTHORIZATION',
        'created_utc':runner.utc(),'manifest':runner.file_record(manifest_path),'machine_readiness':runner.file_record(machine_path),
        'evidence_file_count':len(evidence),'registered_retired_identities':len(processes),
        'validation_record_passed':True,'machine_budget_passed':True,'authorization_record':None,'frozen_protocol':None,
        'new_deadline_created':False,'original_machine_started_utc':machine['machine_started_utc'],
        'original_deadline_utc':machine['deadline_utc'],'api_calls':0,'fits':0,'launches':0,'signals':0,
        'external_data_read':False,'full_run_launch_ready':False}
    runner.write_new(OUT/'prelaunch_assembly_result_001.json',result)
    print(json.dumps(result,ensure_ascii=False))


if __name__=='__main__':main()
