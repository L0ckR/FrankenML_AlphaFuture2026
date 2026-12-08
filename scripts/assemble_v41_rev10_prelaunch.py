"""Assemble reviewed readiness only; no authorization, deadline or execution."""
import importlib.util
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
def load(name):
    spec=importlib.util.spec_from_file_location(name,ROOT/'scripts'/(name+'.py'))
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module

def main():
    r=load('run_v41_rev10_comparison');h=load('v41_rev10_prerequisites')
    r.require(not r.USER_EXTENSION_PATH.exists() and not r.PROTOCOL_OUTPUT.exists()
        and not (h.OUT/'live_tracing').exists(),'Only unauthorized metadata preparation is allowed')
    functional,evidence=h.bounded_evidence()
    reuse=r.read(h.OUT/'constructor_reuse_001.json')
    archive={**reuse['candidate_archive'],'source_files':reuse['candidate_source_files']}
    h.validate_constructor_reuse({'v41':archive})
    h.validate_machine_budget(r.read(h.OUT/'machine_readiness_final.json'),h.host_helper().host())
    value={'schema':'v41_rev10_prelaunch_stage_validation_v1','candidate_sha256':h.CANDIDATE,
        'source_sha256':archive['source_files'],'quality_claim':False,'full_run_qualified':False,
        'new_fits':0,'new_api_calls':0,'new_constructors':0,'new_full_wave_authorized':False,
        'bounded_completed_counts':{'live_calls':functional['validation']['new_live_MiMo_calls'],
            'physical_fits':functional['validation']['actual_training_operations'],
            'full_refits':functional['validation']['full_TRAIN_refits']},
        'scope':'Completed bounded rev15 evidence plus new metadata checks only; no repetition or quality promotion.'}
    for key,path in {'bounded_functional_validation':h.VALIDATION/'functional_validation_001.json',
        'constructor_reuse':h.OUT/'constructor_reuse_001.json',
        'current_host_readiness':h.OUT/'machine_readiness_final.json',
        'runner_contract':h.OUT/'orchestration_draft_validation_001.json',
        'independent_review':h.OUT/'independent_orchestration_review_001.json'}.items():
        value[key]=r.file_record(path);evidence[str(path.resolve())]=value[key]['sha256']
    for key in ('runner_contract','independent_review'):
        for path,digest in r.read(value[key]['path'])['source_sha256'].items():
            r.require(r.sha(path)==digest,'Reviewed source changed');evidence[path]=digest
    evidence[str(Path(__file__).resolve())]=r.sha(__file__)
    value['evidence_files']=[{'path':path,'sha256':digest} for path,digest in sorted(evidence.items())]
    out=h.OUT/'prelaunch_checks.json';r.write_new(out,value);r.validation_record(out,archive)
    print(r.json.dumps({'prelaunch':r.file_record(out),'metadata_pins':len(evidence),
        'fits':0,'api_calls':0,'constructors':0,'authorization_created':False,'protocol_created':False}))

if __name__=='__main__':main()
