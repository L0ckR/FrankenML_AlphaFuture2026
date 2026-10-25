"""Derived-index replay of one real rejected worker; no full-run qualification."""
import argparse
import copy
import hashlib
import importlib.util
import json
from pathlib import Path

parser=argparse.ArgumentParser();parser.add_argument('--trial',type=Path,required=True);parser.add_argument('--output',type=Path,required=True);args=parser.parse_args()
trial=args.trial.resolve();original_work=trial.parent.parent;out=args.output.resolve();out.mkdir(parents=True,exist_ok=False)
work=out/'derived_work';target=work/'trials'/trial.name;target.mkdir(parents=True)
sha=lambda path:hashlib.sha256(Path(path).read_bytes()).hexdigest()
record=lambda path:{'path':str(Path(path).resolve()),'sha256':sha(path)}
originals=[];copied=[]
for name in ('candidate.json','request.json','result.json','execution.json'):
    source=trial/name;destination=target/name;destination.write_bytes(source.read_bytes())
    assert sha(source)==sha(destination)
    originals.append(record(source));copied.append(record(destination))
source=trial/'evidence.json';raw=json.loads(source.read_text());row=copy.deepcopy(raw)
assert row['status']=='rejected' and row['training_started'] is False and row['training_completed'] is False
row['path']=str(target)
assert {k:v for k,v in row.items() if k!='path'}=={k:v for k,v in raw.items() if k!='path'}
(target/'evidence.json').write_text(json.dumps(row,indent=2)+'\n');originals.append(record(source))
(work/'trials.json').write_text(json.dumps([row],indent=2)+'\n')
log=original_work/'events.jsonl';prefix=log.read_bytes();prefix=prefix[:prefix.rfind(b'\n')+1]
(work/'events.jsonl').write_bytes(prefix)
assert log.read_bytes()[:len(prefix)]==prefix
auditor=Path('scripts/audit_v41_tools.py').resolve();spec=importlib.util.spec_from_file_location('v41_actual_rejection_audit',auditor)
module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
module.verify_dependencies()
consumer=module.consumer_module()
proof=module.prefit_rejection_audit(work,strict_json=consumer.strict_json,primary_split_hash=row['split_hash'])
assert proof['passed'] and len(proof['verified'])==1,proof
report={'schema':'v41_prefit_actual_metadata_replay_v1','status':'PASS','qualifier':record(auditor),
    'candidate_sha256':module.ARCHIVE_SHA256['v41'],'scope':'Prefit rejection audit only, not full live-run qualification.',
    'original_trial_id':trial.name,'original_completed_worker_metadata':originals,'byte_exact_copies':copied,
    'explicit_derivations':{'evidence_path_relocated_only':True,'trial_index_assembled_from_actual_evidence':True,
        'synthetic_index_envelope_not_written_by_original_helper':True,'no_model_or_execution_fields_fabricated':True},
    'journal_capture':{'source_log_path':str(log),'captured_complete_prefix_bytes':len(prefix),
        'prefix_sha256':hashlib.sha256(prefix).hexdigest(),'derived_copy':record(work/'events.jsonl')},
    'proof':proof,'evidence_files':[record(__file__),record(work/'trials.json'),record(target/'evidence.json'),*originals,*copied],
    'api_calls':0,'model_fits':0,'external_data_read':False,'original_artifacts_modified':False}
path=out/'summary.json';path.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps({'status':'PASS','summary':record(path)}))
