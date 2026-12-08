"""Compose immutable reused model evidence with new reviewed host orchestration.

This performs metadata checks only. It does not create user authorization,
clocks, protocol, watcher, provider probe, or training processes.
"""
import copy
import importlib.util
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
HERE=ROOT/'scripts'
OUT=ROOT/'experiments/v41_rev8_three_hour_20261025'

def load(name):
    spec=importlib.util.spec_from_file_location(name,HERE/(name+'.py'))
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module


def main():
    r=load('run_v41_rev8_comparison');h=load('v41_rev8_host_transition')
    r.require(not r.USER_EXTENSION_PATH.exists() and not r.PROTOCOL_OUTPUT.exists(),
        'Assemble before root authorization/freeze')
    old_path=h.OLD_ROOT/'prelaunch_checks.json'
    r.require(r.sha(old_path)==h.PINS['prelaunch_checks.json'],'Historical validation changed')
    value=copy.deepcopy(r.read(old_path))
    value.update(schema='v41_rev8_prelaunch_stage_validation_v1',
        scope='Unchanged rev13 model evidence reused exactly; new rev8 host-bound metadata checks only. No new fit/API/constructor or quality claim.',
        inherited_model_validation=r.file_record(old_path),
        reused_exact_model_proof_counts={'live_calls':4,'physical_worker_fits':6,'full_refit_workers':2},
        current_orchestration_new_counts={'live_calls':0,'physical_worker_fits':0,'full_refit_workers':0,'constructors':0},
        historical_proofs_are_new_measurements=False)
    evidence={row['path']:row['sha256'] for row in value['evidence_files']}
    def add(path):
        record=r.file_record(path);r.require(record['path'] not in evidence or evidence[record['path']]==record['sha256'],'Evidence conflict')
        evidence[record['path']]=record['sha256'];return record
    for field,name in [('runner_contract','orchestration_draft_validation_002.json'),
                       ('independent_review','independent_orchestration_review_001.json')]:
        value[field]=add(OUT/name)
        record=r.read(OUT/name)
        r.require(record.get('status') in {'PASS','PASS_REVIEW'} and record.get('candidate_sha256')==r.CANDIDATE_SHA256,
            'New reviewed source contract required')
        for path,digest in record['source_sha256'].items():
            r.require(r.sha(path)==digest,'Current reviewed source changed');add(path)
    for path in (old_path,OUT/'host_transition_001.json',OUT/'machine_readiness_final.json',Path(__file__)):
        add(path)
    value['host_transition']=r.file_record(OUT/'host_transition_001.json')
    value['current_host_readiness']=r.file_record(OUT/'machine_readiness_final.json')
    value['reused_constructor_contracts']=add(h.OLD_ROOT/'preparation_002/contracts.json')
    value['evidence_files']=[{'path':path,'sha256':digest} for path,digest in sorted(evidence.items())]
    previous,roots=h.historical_evidence()
    h.validate_machine_budget(r.read(OUT/'machine_readiness_final.json'),h.host())
    r.write_new(OUT/'prelaunch_checks.json',value)
    r.validation_record(OUT/'prelaunch_checks.json',previous['archives']['v41'])
    r.validate_contracts(previous['contracts_file']['path'],previous['archives'],previous['cases'])
    print(r.json.dumps({'prelaunch':r.file_record(OUT/'prelaunch_checks.json'),'sealed_files':len(evidence),
        'fits':0,'api_calls':0,'constructors':0,'launches':0,'authorization_created':False}))

if __name__=='__main__':main()
