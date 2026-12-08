"""Assemble bounded rev9 evidence; never authorize, probe, train, freeze, or launch."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import zipfile

import run_v41_rev4_comparison as runner


def main():
    base=runner.ROOT/'versions/v41_rev9_openrouter_reasoning/validation'
    work=runner.ROOT/'experiments/v41_rev4_three_hour_20261025'
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--review',type=Path,required=True)
    parser.add_argument('--canonical-observer',type=Path,default=base/'canonical_observer_contract_001.json')
    parser.add_argument('--equivalence',type=Path,default=base/'execution_equivalence_001.json')
    parser.add_argument('--output',type=Path,default=base/'prelaunch_checks.json')
    args=parser.parse_args()
    archive_path=runner.ROOT/'submissions/frankenml_solution_v41_rev9_openrouter_reasoning_candidate_flat.zip'
    runner.require(runner.sha(archive_path)==runner.CANDIDATE_SHA256,'Exact candidate required')
    with zipfile.ZipFile(archive_path) as archive:
        sources={n:hashlib.sha256(archive.read(n)).hexdigest() for n in archive.namelist()}
    runner.require(len(sources)==57 and all('/' not in n and n.endswith('.py') for n in sources),'Flat exact source inventory required')
    refs={
        'historical_validation':runner.HISTORICAL_VALIDATION_PATH,
        'execution_equivalence':args.equivalence,
        'fresh_execution_contract':base/'actual_compatibility_001/summary.json',
        'fresh_execution_retirement':base/'actual_compatibility_001/process_retired.json',
        'offline_transport_contract':base/'source_contract_002.json',
        'planner_live_contract':base/'live_failure_contract_001/summary.json',
        'canonical_observer_contract':args.canonical_observer,
        'independent_review':args.review,
    }
    extras=[base/'release_evidence_placeholder.json'] if False else [
        base.parent/'release.json',base/'exact_archive_001.json',base/'independent_fresh_live_replay_001.json',
        base/'independent_transport_review_001/summary.json',base/'rev4_orchestration_001.json',
        work/'preparation_001/contracts.json',work/'preparation_001/started.json',
        work/'machine_readiness_final.json',work/'independent_prelaunch_retirement_001.json',
        work/'monitor_source_equivalence_001.json']
    files={}
    def add(record):
        exact=runner.file_record(runner.check_file(record));files[exact['path']]=exact
    def gather(value):
        if isinstance(value,dict):
            if {'path','sha256'} <= value.keys():add({k:value[k] for k in ('path','sha256')})
            for child in value.values():gather(child)
        elif isinstance(value,list):
            for child in value:gather(child)
    for path in [*refs.values(),*extras]:
        add(runner.file_record(path));gather(runner.read(path))
    audit=runner.read(base/'rev4_orchestration_001.json')
    runner.require(audit.get('status')=='PASS' and audit.get('runner_tests')==53,'Current orchestration tests required')
    for path,digest in audit['source_sha256'].items():add({'path':path,'sha256':digest})
    add(runner.file_record(__file__))
    checks=('historical_validation_preserved','execution_equivalence','fresh_execution_contract',
        'offline_transport_contract','planner_live_contract','canonical_observer_contract','independent_review','runner_contract')
    result={'schema':'v41_rev4_prelaunch_stage_validation_v1','candidate_sha256':runner.CANDIDATE_SHA256,
        'source_sha256':sources,'pipeline_revision':'v41_rev4','model_revision':'v41_rev9','quality_claim':False,
        'new_live_provider_calls':1,'historical_preparation_live_calls':47,
        'new_physical_base_fits':6,'new_full_refit_workers':2,
        'historical_execution_scope':'Previous rev8 exact 33-fit/7-refit evidence remains historical; current execution-equivalence is explicit and new six fits have their own archive-bound receipts.',
        'local_live_provider':'OpenCode Go mimo-v2.6-flash; OpenRouter/Qwen support is not exercised by this local three-hour run.',
        'authorization_record_created':False,'checks':dict.fromkeys(checks,True),
        **{key:runner.file_record(path) for key,path in refs.items()},
        'evidence_files':sorted(files.values(),key=lambda r:r['path'])}
    runner.require(not args.output.exists(),'Never overwrite a prelaunch manifest')
    staging=args.output.with_suffix('.json.staging');runner.write_new(staging,result)
    runner.validation_record(staging,{'sha256':runner.CANDIDATE_SHA256,'source_files':sources})
    staging.rename(args.output)
    print(json.dumps({'status':'PASS','manifest':runner.file_record(args.output),'evidence_files':len(files),
        'authorized_or_launched':False}))


if __name__=='__main__':main()
