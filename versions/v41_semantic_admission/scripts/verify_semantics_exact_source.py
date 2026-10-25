"""No-fit final ZIP semantic tests and saved successful-recipe identity replay."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--archive',type=Path,required=True);p.add_argument('--output',type=Path,required=True);args=p.parse_args()
base=Path(__file__).resolve().parents[1]
source=args.source.resolve();out=args.output.resolve();out.mkdir(parents=True,exist_ok=False)
sha=lambda path:hashlib.sha256(Path(path).read_bytes()).hexdigest()
rec=lambda path:{'path':str(Path(path).resolve()),'sha256':sha(path)}
prior=json.loads((base/'validation/independent_semantic_review_001.json').read_text())
inputs=prior['saved_success_recipe_replay']['sources']
assert all(sha(row['path'])==row['sha256'] for row in inputs)
env=dict(os.environ,V41_SOURCE_DIR=str(source),PYTHONDONTWRITEBYTECODE='1')
run=subprocess.run([sys.executable,'-B','-m','unittest','discover','-s',str(base/'tests'),'-p','test_semantic_admission.py','-v'],env=env,text=True,capture_output=True)
(out/'tests.log').write_text(run.stdout+run.stderr);assert run.returncode==0
code='''import hashlib,json,pathlib,sys
sys.path.insert(0,sys.argv[1])
from frankenml_candidates import effective_config
from frankenml_search import sanitize
inputs=json.loads(sys.argv[2]);result={}
for source,task,metric in zip(inputs,['regression','classification'],['rmse','macro_f1']):
 for row in json.loads(pathlib.Path(source['path']).read_text()):
  if row.get('status')=='ok':
   identity=effective_config(sanitize(row['candidate']),task_type=task,metric=metric)
   result[task+'/'+row['trial_id']]=hashlib.sha256(json.dumps(identity,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
print(json.dumps(result))
'''
old=Path('versions/v40_lossless_context/validation/actual_payload_001/exact_zip').resolve()
identities=[]
for selected in (old,source):
 run=subprocess.run([sys.executable,'-B','-c',code,str(selected),json.dumps(inputs)],text=True,capture_output=True,env=env)
 assert run.returncode==0,run.stderr
 identities.append(json.loads(run.stdout))
assert identities[0]==identities[1] and len(identities[1])==125
replay={'status':'PASS','records':125,'by_task':{'regression':73,'classification':52},'all_effective_identities_unchanged':True,'identities':identities[1],'sources':inputs,'old_source_inventory':{path.name:sha(path) for path in old.glob('*.py')}}
(out/'success_recipe_replay.json').write_text(json.dumps(replay,indent=2)+'\n')
report={'schema':'v41_semantic_admission_source_contract_v1','status':'PASS','candidate_sha256':sha(args.archive),'source_sha256':{path.name:sha(path) for path in source.glob('*.py')},'checks':{'inherited_residual_log_target_rejected':True,'explicit_baseline_reset_accepted':True,'successful_saved_recipes_unchanged':True,'rejection_feedback_preserved':True},'api_calls':0,'model_fits':0,'external_data_read':False,'test_count':13,'successful_saved_recipes_replayed':125,'evidence_files':[rec(__file__),rec(base/'tests/test_semantic_admission.py'),rec(out/'tests.log'),rec(out/'success_recipe_replay.json'),rec(base/'validation/captured_candidate_preflight_002.json')]+inputs}
(out/'summary.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps({'status':'PASS','summary':rec(out/'summary.json')}))
