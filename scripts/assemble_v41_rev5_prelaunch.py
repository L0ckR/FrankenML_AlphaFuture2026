"""Seal current rev10 preparation evidence; never authorize, probe, train or launch."""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import zipfile

import run_v41_rev5_comparison as runner


def main():
    base = runner.ROOT / 'versions/v41_rev10_cleaning_wire/validation'
    work = runner.ROOT / 'experiments/v41_rev5_three_hour_20261025'
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--review', type=Path, required=True)
    parser.add_argument('--orchestration', type=Path, default=base/'rev5_orchestration_001.json')
    parser.add_argument('--readiness', type=Path, default=work/'machine_readiness_final.json')
    parser.add_argument('--output', type=Path, default=base/'prelaunch_checks_rev5.json')
    args = parser.parse_args()
    archive_path = runner.ROOT/'submissions/frankenml_solution_v41_rev10_cleaning_wire_candidate_flat.zip'
    runner.require(runner.sha(archive_path) == runner.CANDIDATE_SHA256, 'Exact current candidate required')
    with zipfile.ZipFile(archive_path) as archive:
        sources = {n:hashlib.sha256(archive.read(n)).hexdigest() for n in archive.namelist()}
    runner.require(len(sources)==57 and all(Path(n).name==n and n.endswith('.py') for n in sources),
        'Exact 57 flat Python sources required')
    refs = {
        'historical_validation': runner.HISTORICAL_VALIDATION_PATH,
        'execution_equivalence': base/'execution_equivalence_001.json',
        'fresh_execution_contract': base/'cleaning_execution_exactzip_001/summary.json',
        'fresh_execution_retirement': base/'cleaning_execution_exactzip_001/process_retired.json',
        'parser_contract': base/'source_contract_002.json',
        'cleaning_wire_replay': base/'captured_cleaning_replay_001/summary.json',
        'cleaning_observer_contract': base/'cleaning_wire_auditor_validation_002.json',
        'canonical_observer_contract': base/'canonical_observer_contract_001.json',
        'independent_auditor_review': base/'independent_auditor_review_001/summary.json',
        'independent_review': args.review,
        'runner_contract': args.orchestration,
    }
    extras = [base/'exact_archive_001.json', base/'independent_source_review_001.json',
        base/'helper_path_collision_incident_001.json',
        work/'preparation_001/contracts.json', work/'preparation_001/started.json',
        work/'independent_partition_comparison_001.json', args.readiness]
    files = {}
    def add(record):
        exact = runner.file_record(runner.check_file(record))
        previous = files.get(exact['path'])
        runner.require(previous is None or previous==exact, 'Conflicting source identities in active manifest')
        files[exact['path']] = exact
    def gather(value):
        if isinstance(value, dict):
            if {'path','sha256'} <= value.keys(): add({k:value[k] for k in ('path','sha256')})
            for child in value.values(): gather(child)
        elif isinstance(value, list):
            for child in value: gather(child)
    for path in [*refs.values(), *extras]:
        add(runner.file_record(path)); gather(runner.read(path))
    # The old two reports remain raw incident evidence, not accepted dependency
    # closures. Their stale helper hash is deliberately not substituted or waived.
    incident = runner.read(base/'helper_path_collision_incident_001.json')
    runner.require(incident.get('status')=='CONFIRMED_PROVENANCE_FAILURE'
        and incident.get('prior_exact_bytes_available') is False
        and all(row.get('current_dependency_closure_status')=='FAIL'
            and row.get('authoritative_current_pass') is False for row in incident['affected_raw_reports']),
        'Prior helper provenance failure must remain explicit')
    current_parser = runner.read(refs['parser_contract'])
    runner.require(current_parser.get('status')=='PASS'
        and current_parser.get('current_replay_dependency_closure_passed') is True
        and current_parser.get('helper_collision_incident')==runner.file_record(base/'helper_path_collision_incident_001.json'),
        'New parser execution and current closure must replace neither historical raw report')
    orchestration = runner.read(args.orchestration)
    runner.require(orchestration.get('status')=='PASS', 'Current orchestration tests required')
    runner.require(isinstance(orchestration.get('source_sha256'), dict) and orchestration['source_sha256'],
        'Current orchestration source inventory required')
    for path,digest in orchestration['source_sha256'].items(): add({'path':path,'sha256':digest})
    add(runner.file_record(__file__))
    checks = ('historical_validation_preserved','execution_equivalence','fresh_execution_contract',
        'parser_contract','cleaning_wire_replay','cleaning_observer_contract','canonical_observer_contract',
        'independent_auditor_review','independent_review','runner_contract')
    result = {'schema':'v41_rev5_prelaunch_stage_validation_v1',
        'candidate_sha256':runner.CANDIDATE_SHA256,'source_sha256':sources,
        'pipeline_revision':'v41_rev5','model_revision':'v41_rev10','quality_claim':False,
        'new_live_provider_calls':0,'historical_preparation_live_calls':48,
        'launch_provider_probe_separate':True,'new_physical_base_fits':4,
        'new_full_refit_workers':1,'new_classification_fits':0,
        'historical_execution_scope':'Rev9 six-case compatibility evidence, including classification, remains historical. Exactly 56 execution modules match; only the canonical cleaning wire admission in LLM changed. Current regression has four independent actual workers and one full refit. Live behavior and quality equivalence are not claimed.',
        'functional_vs_quality':'The locked cleaning recipe has mixed temporal gains and fails the all-window nonworse predicate. Functional checks do not override selection or make a promotion claim.',
        'historical_invalid_provenance':runner.file_record(base/'helper_path_collision_incident_001.json'),
        'local_live_provider':'OpenCode Go mimo-v2.6-flash; OpenRouter/Qwen support remains locally unbenchmarked.',
        'authorization_record_created':False,'checks':dict.fromkeys(checks,True),
        **{key:runner.file_record(path) for key,path in refs.items()},
        'evidence_files':sorted(files.values(),key=lambda row:row['path'])}
    runner.require(not args.output.exists(), 'Never overwrite a prelaunch manifest')
    staging=args.output.with_suffix('.json.staging')
    runner.write_new(staging,result)
    runner.validation_record(staging,{'sha256':runner.CANDIDATE_SHA256,'source_files':sources})
    staging.rename(args.output)
    print(json.dumps({'status':'PASS','manifest':runner.file_record(args.output),
        'evidence_files':len(files),'authorized_or_launched':False}))


if __name__=='__main__': main()
