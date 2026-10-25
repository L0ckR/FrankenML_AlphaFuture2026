"""No-fit replay of actual synthetic fit diagnostics through paired feedback.

The paired envelope is synthetic and only tests projection/claim transport;
it is not a claim that validate_recipe_pair actually dispatched these fits.
"""
import argparse
import copy
import hashlib
import json
from pathlib import Path
import sys
import zipfile
import tempfile

p=argparse.ArgumentParser();p.add_argument('--candidate',type=Path,required=True)
p.add_argument('--synthetic-proof',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
a=p.parse_args()
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
with tempfile.TemporaryDirectory() as tmp:
    with zipfile.ZipFile(a.candidate) as z:
        assert all('/' not in n and n.endswith('.py') for n in z.namelist())
        z.extractall(tmp)
    sys.path.insert(0,tmp)
    from frankenml_context import compact_tool_result,size
    from frankenml_research import make_observed_facts
    from frankenml_evidence_memory import sha256
    proof=json.loads((a.synthetic_proof/'summary.json').read_text())
    assert proof['status']=='PASS' and proof['candidate_sha256']==sha(a.candidate)
    source_files=[];evaluations={'baseline':[],'candidate':[]}
    for side in evaluations:
        for index,name in enumerate(('single_fair','two_period_fair')):
            file=a.synthetic_proof/(name+'.json');source_files.append({'path':str(file.resolve()),'sha256':sha(file)})
            source=json.loads(file.read_text());h=source['metadata']['temporal_history']['validation_diagnostics']
            identity={'recipe':source['candidate'],'split_hash':sha256(['synthetic-envelope',name]),
                      'seed':20261028,'threads':1,'memory_mb':1024,'time_cap_seconds':30.}
            evaluations[side].append({'fold_id':'temporal_'+str(index),'fit_trial_id':name+'_'+side,
                'split_hash':identity['split_hash'],'status':'ok','metric':'rmse',
                'score':h['errors']['overall']['rmse'],'source_record_sha256':sha(file),
                'execution_identity':identity,'execution_identity_sha256':sha256(identity),
                'time_cap_seconds':30.,'completion_evidence':{'complete':True},'temporal_history_diagnostics':h})
    raw={'trial_id':'synthetic_pair','tool':'validate_recipe_pair','status':'ok',
         'baseline_trial_id':'synthetic_baseline','evaluations':evaluations,
         'new_training_performed':False,'per_fit_time_cap_seconds':30.}
    original=copy.deepcopy(raw)
    checks=[]
    for budget in (3200,1200):
        delivered=compact_tool_result(raw,maximum=budget)
        facts={r['fact_id']:r['value'] for r in make_observed_facts({'research_results':[delivered]})}
        visible=delivered.get('temporal_history_folds',[])
        assert size(delivered)<=budget and raw==original
        assert visible or budget<3200
        for fold in visible:
            support=fold['history']['training_support']
            prefix='synthetic_pair:secondary.'+fold['side']+'.'+fold['fold_id']+'.temporal_history.training_support.'
            assert facts[prefix+'warm_training_rows']==support['warm_training_rows']
            assert facts[prefix+'effective_baseline']==support['effective_baseline']
            assert facts[prefix+'training_target_scale']==support['training_target_scale']
            assert facts[prefix+'effective_loss']=='fair'
        assert len(visible)+delivered.get('temporal_history_folds_omitted',{}).get('count',0)==4
        if not visible:assert not any('training_support' in k for k in facts)
        checks.append({'budget':budget,'delivered_size':size(delivered),'visible_folds':len(visible),
                       'omitted_folds':delivered.get('temporal_history_folds_omitted',{}).get('count',0),
                       'support_fact_count':sum('training_support' in k for k in facts),'passed':True})
    report={'status':'PASS','candidate_sha256':sha(a.candidate),'synthetic_summary_sha256':sha(a.synthetic_proof/'summary.json'),
            'source_files':source_files,'checks':checks,'fits':0,'api_calls':0,'external_data_read':False,
            'scope':'Synthetic paired envelope over actual saved synthetic model diagnostics; serialization only',
            'script':str(Path(__file__).resolve()),'script_sha256':sha(__file__)}
    with a.output.open('x') as out:json.dump(report,out,indent=2,sort_keys=True)
    print(json.dumps(checks))
