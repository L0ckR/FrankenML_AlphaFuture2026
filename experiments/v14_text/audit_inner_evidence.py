from __future__ import annotations
import hashlib, json, re, sys, zipfile
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import log_loss, ndcg_score, roc_auc_score, silhouette_score

ROOT = Path('/home/lockr/projects/FrankenML_AlphaFuture2026')
BASE = ROOT / 'experiments/v14_text/holdout'
sys.path.insert(0, str(ROOT / 'scripts'))
from export_llm_evidence import export

def read(path):
    return json.loads(path.read_text())

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def events(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]

def fingerprint(candidate):
    keys = ('family','params','features','target_transform','class_weight_power','feature_code','feature_request')
    value = {k:candidate[k] for k in keys if k in candidate and not (k=='feature_request' and candidate.get('feature_code'))}
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(',',':')).encode()).hexdigest()[:16]

def geometry(train, valid, columns, metadata, seed):
    # Independent reproduction of the published fixed scoring geometry.
    outputs = []
    for column in columns:
        a, b = train[column], valid[column]
        if pd.api.types.is_numeric_dtype(a):
            a = pd.to_numeric(a, errors='coerce').to_numpy(dtype=float)
            b = pd.to_numeric(b, errors='coerce').to_numpy(dtype=float)
            a = np.where(np.isfinite(a), np.clip(a,-1e20,1e20), np.nan)
            b = np.where(np.isfinite(b), np.clip(b,-1e20,1e20), np.nan)
            clean = a[np.isfinite(a)]
            median = float(np.median(clean)) if len(clean) else 0.
            a, b = np.where(np.isfinite(a),a,median), np.where(np.isfinite(b),b,median)
            if metadata.get('evaluation_transform')=='log1p_standardize_train' and np.all(a>=0):
                a,b=np.log1p(a),np.log1p(np.maximum(b,0))
            scale=float(np.std(a));scale=scale if scale>1e-12 else 1.
            outputs.append(np.clip((b-float(np.mean(a)))/scale,-1e20,1e20))
        else:
            a=('V:'+a.astype('string')).fillna('M:');b=('V:'+b.astype('string')).fillna('M:')
            vocabulary=sorted(a.value_counts().nlargest(31).index.tolist())
            outputs.extend(b.eq(v).to_numpy(dtype=float) for v in vocabulary)
            outputs.append((~b.isin(vocabulary)).to_numpy(dtype=float))
    matrix=np.column_stack(outputs).astype(np.float32)
    indices=np.arange(len(valid))
    if len(indices)>2000:
        indices=np.sort(np.random.default_rng(seed).choice(indices,2000,replace=False))
    return matrix[indices],indices

def prepare_score(meta, profile, train, a, b, seed):
    task_type=meta['task_type'];metric=meta['metric'];truth=None;groups=None;matrix=None;indices=None
    if task_type in ('classification','regression','ranking'):
        truth=train[meta['target']].to_numpy()[b]
    if task_type=='classification':
        classes=[r['class_label'] for r in profile['target_summary']['class_counts']]
        mapping={c:i for i,c in enumerate(classes)}
        truth=np.asarray([mapping[x] for x in truth],dtype=int)
    if task_type=='ranking':
        groups=train[meta['group_column']].to_numpy()[b]
    if task_type=='clustering':
        ignored=set(meta.get('id_columns',[])+[meta.get('target'),meta.get('group_column')])
        columns=[c for c in train if c not in ignored]
        matrix,indices=geometry(train.iloc[a],train.iloc[b],columns,profile['task_metadata'],seed)
    def score(prediction):
        pred=np.asarray(prediction,dtype=float)
        if not np.isfinite(pred).all():raise ValueError('Nonfinite stored validation prediction')
        if task_type=='anomaly_detection':return None
        if task_type=='regression':return float(np.sqrt(np.mean((truth.astype(float)-pred.reshape(-1))**2)))
        if task_type=='classification':
            if pred.ndim==1:pred=np.eye(len(classes))[pred.astype(int)]
            if pred.shape!=(len(truth),len(classes)):raise ValueError('Probability shape mismatch')
            pred=np.clip(pred,0,1);pred=pred/pred.sum(axis=1,keepdims=True)
            return float(roc_auc_score(truth,pred[:,1])) if metric=='roc_auc' else float(log_loss(truth,pred,labels=np.arange(len(classes))))
        if task_type=='clustering':
            if not np.equal(pred,np.floor(pred)).all():raise ValueError('Noninteger cluster IDs')
            return float(silhouette_score(matrix,pred[indices].astype(int)))
        gains=np.exp2(truth.astype(float))-1
        scores=[]
        for group in pd.unique(groups):
            selected=np.flatnonzero(groups==group)
            scores.append(1. if len(selected)==1 or not gains[selected].any() else float(ndcg_score(
                gains[selected][None,:],pred[selected][None,:],k=10,ignore_ties=False)))
        return float(np.mean(scores))
    return score

def main():
    protocol=read(BASE/'protocol.json');case_names=list(protocol['cases']);modes=protocol['modes']
    expected=[(mode,name) for mode in modes for name in case_names]
    missing=[f'{mode}/{name}' for mode,name in expected if not (BASE/'runs'/mode/name/'result.json').is_file()]
    if missing:raise RuntimeError('Wait until every run is complete: '+', '.join(missing))
    archive=Path(protocol['archive']);archive_ok=digest(archive)==protocol['archive_sha256']
    with zipfile.ZipFile(archive) as file:source={name:file.read(name) for name in file.namelist()}
    all_results=[];paired={};settings=protocol['settings']
    frozen_scripts={**protocol['reference_script_sha256'],'run_llm_benchmark.py':protocol['runner_sha256']}
    frozen_script_checks={name:digest(ROOT/'scripts'/name)==expected_hash for name,expected_hash in frozen_scripts.items()}
    for mode,name in expected:
        path=BASE/'runs'/mode/name;task=path/'task';result=read(path/'result.json')
        report=read(task/'frankenml_report.json');runtime=read(task/'frankenml_runtime.json')
        work=Path(report['run_directory']).resolve()
        if not work.is_relative_to(task.resolve()):raise ValueError('Unsafe run path')
        trials=read(work/'trials.json');refits=read(work/'refits.json');profile=read(work/'profile.json')
        llm=events(work/'llm_events.jsonl');indexed={r['trial_id']:r for r in trials};positions={r['trial_id']:i for i,r in enumerate(trials)}
        meta=protocol['cases'][name]['metadata']
        train=pd.read_csv(task/'data/train.csv',dtype={c:str for c in meta['id_columns']})
        with np.load(work/'split.npz',allow_pickle=False) as f:a,b=f['train_idx'],f['valid_idx']
        split_sha=hashlib.sha256(a.astype(np.int64).tobytes()+b.astype(np.int64).tobytes()).hexdigest()
        paired[(mode,name)]=(a,b)
        replay=prepare_score(meta,profile,train,a,b,settings['seed'])
        checks={'frozen_archive_unchanged':archive_ok,'frozen_harness_and_references':all(frozen_script_checks.values()),
                'flat_sources_match_archive':all((task/filename).read_bytes()==content for filename,content in source.items()),
                'protocol_hash_matches':result['protocol_sha256']==digest(BASE/'protocol.json'),
                'inputs_unchanged':all(digest(task/k)==v for k,v in protocol['cases'][name]['input_sha256'].items() if k!='metadata.json'),
                'runtime_complete':runtime.get('returncode')==0 and runtime.get('submission_verified') is True,
                'split_disjoint':not len(np.intersect1d(a,b)),
                'split_covers_training':np.array_equal(np.sort(np.concatenate([a,b])),np.arange(len(train))),
                'split_report_matches':report['split_hash']==split_sha,
                'correct_mode':report['llm_enabled']==(mode=='adaptive' and meta['task_type']!='anomaly_detection'),
                'selected_full_refit':report['submission_provenance']['full_refit_complete'] is True}
        if meta['task_type']=='ranking':checks['query_disjoint']=not set(train.iloc[a][meta['group_column']])&set(train.iloc[b][meta['group_column']])
        if meta['task_type'] in ('clustering','anomaly_detection'):checks['no_training_target']=report['target'] is None and not any(v.get('role')=='target' for v in profile['dictionary'])
        trial_checks=[];metric_differences=[]
        for record in trials:
            directory=work/'trials'/record['trial_id'];candidate=record['candidate']
            item={'trial_id':record['trial_id'],'status':record['status'],
                  'candidate_record_matches':read(directory/'candidate.json')==candidate,
                  'candidate_fingerprint_matches':fingerprint(candidate)==record['fingerprint'],
                  'same_split':record['split_hash']==split_sha}
            if candidate.get('parent_id'):
                item['parent_precedes_child']=candidate['parent_id'] in positions and positions[candidate['parent_id']]<positions[record['trial_id']]
            if candidate.get('feature_code'):
                item['code_bytes_match_candidate']=(directory/'features.py').read_text()==candidate['feature_code']
            if (directory/'request.json').is_file():
                request=read(directory/'request.json')
                item['worker_recipe_matches']=(request['candidate']=={k:v for k,v in candidate.items() if k!='feature_code'})
                item['worker_controls_match']=request['seed']==settings['seed'] and request['threads']==settings['threads'] and request['metric']==report['metric'] and request['task_type']==meta['task_type']
            if record['status']=='ok':
                with np.load(directory/'predictions.npz',allow_pickle=False) as f:prediction=f['valid_pred'];outer_shape=f['test_pred'].shape
                value=replay(prediction)
                item.update(training_confirmed=record['training_completed'] is True,training_rows_correct=record['actual_training_rows']==len(a),
                            validation_rows_correct=record['actual_validation_rows']==len(b),test_shape_correct=outer_shape[0]==meta['test_rows'],replayed_score=value,recorded_score=record['score'])
                item['training_target_rows_correct']=record['actual_training_target_rows']==(0 if meta['task_type'] in ('clustering','anomaly_detection') else len(a))
                if value is None:
                    item['score_not_fabricated']=record['score'] is None and record['actual_training_target_rows']==0
                else:
                    difference=abs(value-record['score']);metric_differences.append(difference)
                    item['score_matches']=difference <= (1e-7 if meta['task_type']=='clustering' else 1e-10)
                    item['absolute_metric_error']=difference
            else:item['failure_reported']=bool(record.get('error'))
            item['passed']=all(value for key,value in item.items() if isinstance(value,bool))
            trial_checks.append(item)
        checks['trial_evidence_valid']=all(r['passed'] for r in trial_checks)
        feedback=[]
        for event in llm:
            if event.get('event')!='request':continue
            for row in event.get('evidence_summary',{}).get('trial_evidence',[]):
                actual=indexed.get(row['trial_id']);fields=[k for k in ('status','score','utility') if k in row]
                good=actual is not None and bool(fields) and all(row[k]==actual.get(k) for k in fields)
                if actual is not None:
                    diagnostic_keys=set(actual.get('diagnostics',{}))
                    if 'per_class' in diagnostic_keys:diagnostic_keys.add('weakest_classes')
                    good=good and set(row.get('diagnostic_keys',[])).issubset(diagnostic_keys)
                    if row.get('error_sha256'):
                        error=str(actual.get('error',''))
                        good=good and row['error_sha256'] in {hashlib.sha256(value.encode()).hexdigest() for value in (error,error[-1200:],error[-2500:])}
                feedback.append({'call':event['call'],'purpose':event['purpose'],'trial_id':row['trial_id'],'matches':good})
            for comparison in event.get('evidence_summary',{}).get('parent_comparisons',[]):
                parent=indexed.get(comparison['parent_id']);child=indexed.get(comparison['child_id'])
                good=parent is not None and child is not None and comparison['parent_score']==parent['score'] and comparison['child_score']==child['score'] and abs(comparison['utility_delta']-(child['utility']-parent['utility']))<1e-12
                feedback.append({'call':event['call'],'purpose':event['purpose'],'parent_id':comparison['parent_id'],'trial_id':comparison['child_id'],'comparison':True,'matches':good})
        checks['feedback_scores_match']=all(r['matches'] for r in feedback)
        counts={'successful_calls':sum(e.get('event')=='response' and e.get('status')=='ok' for e in llm),'calls':sum(e.get('event')=='request' for e in llm)}
        checks['api_counts_match']=counts['successful_calls']==report['llm_usage']['successful_calls'] and counts['calls']==report['llm_usage']['calls']
        if mode=='offline':checks['no_api_calls']=counts['calls']==0
        members=[];refit_by_id={r['trial_id']:r for r in refits}
        iteration_key={'catboost':'iterations','lightgbm':'n_estimators','xgboost':'n_estimators','extra_trees':'n_estimators','histgb':'max_iter','linear':'max_iter','text_linear':'max_iter','lightgbm_ranker':'n_estimators','catboost_ranker':'iterations'}
        for member in report['submission_provenance']['members']:
            identity=member['trial_id'];original=indexed[identity];refit=refit_by_id.get('refit_'+identity,{});directory=work/'refits'/('refit_'+identity)
            lineage=[];seen=set();current=identity
            while current in indexed and current not in seen:
                seen.add(current);lineage.append(current);current=indexed[current]['candidate'].get('parent_id')
            wanted=json.loads(json.dumps(original['candidate']));best=original.get('best_iteration')
            if best and int(best)>0:
                wanted['params'].pop('best_iteration',None);key=iteration_key.get(wanted['family'])
                if key:wanted['params'][key]=int(best)
            refit_controls=refit.get('candidate')==wanted
            row={'trial_id':identity,'weight':member['weight'],'origin':original['origin'],'lineage':lineage,
                 'llm_ancestors':[i for i in lineage if indexed[i]['origin']=='llm'],
                 'full_refit':member['full_data_refit'] is True and refit.get('status')=='ok' and refit.get('training_completed') is True,
                 'full_training_rows':refit.get('actual_training_rows')==len(train),
                 'full_training_target_rows':refit.get('actual_training_target_rows')==(0 if meta['task_type'] in ('clustering','anomaly_detection') else len(train)),
                 'refit_configuration_matches':refit_controls,'refit_evidence_hash_matches':digest(directory/'evidence.json')==member['fit_evidence_sha256']}
            code=original['candidate'].get('feature_code')
            row['llm_generated_code_sources']=[r['trial_id'] for r in trials if code and r['origin']=='llm' and r.get('feature_executed') and r['candidate'].get('feature_code')==code]
            row['passed']=all(v for k,v in row.items() if isinstance(v,bool));members.append(row)
        checks['selected_refit_evidence_valid']=all(m['passed'] for m in members)
        checks['weights_sum_to_one']=abs(sum(m['weight'] for m in members)-1)<1e-10
        checks['submission_checksum_matches']=digest(task/'submission.csv')==report['submission_provenance']['csv_sha256']==result['submission_sha256']
        # Recompute the inner final selection score too; no full-fit test labels.
        with np.load(work/'selected_predictions.npz',allow_pickle=False) as f:selected_pred=f['valid_pred']
        selected_score=replay(selected_pred)
        reported_selection=report.get('selection',{}).get('score')
        checks['selection_metric_replayed']=selected_score is None and reported_selection is None or (selected_score is not None and reported_selection is not None and abs(selected_score-reported_selection)<(1e-7 if meta['task_type']=='clustering' else 1e-10))
        exported=export(task,ROOT/'experiments/v14_text/evidence/holdout'/mode/name)
        checks['evidence_exported']=exported['exported'] is True
        output={'mode':mode,'case':name,'passed':all(checks.values()),'checks':checks,'trials':trial_checks,
                'score_replays':len(metric_differences),'maximum_metric_error':max(metric_differences,default=0.),
                'feedback_checks':feedback,'api_counts':counts,'llm_quality_selection_supported':meta['task_type']!='anomaly_detection','selected_members':members,'selected_inner_score':selected_score,
                'direct_llm_weight':sum(m['weight'] for m in members if m['origin']=='llm'),
                'llm_descendant_weight':sum(m['weight'] for m in members if m['llm_ancestors']),
                'exact_llm_generated_code_weight':sum(m['weight'] for m in members if m['llm_generated_code_sources']),
                'export':exported,'failed_trials':[r['trial_id'] for r in trials if r['status']!='ok']}
        all_results.append(output)
    pair_checks={name:all(np.array_equal(x,y) for x,y in zip(paired[('offline',name)],paired[('adaptive',name)])) for name in case_names}
    audit={'frozen_harness_and_references':frozen_script_checks,'scope':'Both completed frozen v14 text runs, independently checked using supplied training labels and saved inner splits only; no evaluator arrays opened',
           'archive_sha256':protocol['archive_sha256'],'protocol_sha256':digest(BASE/'protocol.json'),'audit_script_sha256':digest(Path(__file__)),
           'passed':all(r['passed'] for r in all_results) and all(pair_checks.values()),'runs':all_results,'paired_inner_splits_identical':pair_checks,
           'evaluator_arrays_opened':False,'release_model_imports':False,'api_calls_made':0,'retrained_models':0,
           'metric_replay_method':'Independent NumPy/sklearn calculation on recorded validation predictions. Ranking uses exp2 relevance, average-tie NDCG@10, equal query weights; clustering independently reconstructs train-only float32 geometry.',
           'limitations':['This validates evidence, not independent outer quality; root scores outer only after all runs complete.',
                          'Anomaly training has no labels: its adaptive-labelled arm intentionally disables LLM calls, uses one fixed ensemble, and is not evidence of autonomous LLM anomaly improvement.',
                          'Direct origin and inherited LLM-code contribution are distinct; do not filter only direct LLM trials to create an offline ablation.',
                          'Export scanning recognizes common credential patterns; root performs exact-key checking separately.']}
    destination=ROOT/'experiments/v14_text/independent_audit.json';destination.write_text(json.dumps(audit,indent=2,ensure_ascii=False)+'\n')
    print(json.dumps({'passed':audit['passed'],'runs':len(all_results),'replayed_scores':sum(r['score_replays'] for r in all_results),
                      'failed_checks':{r['mode']+'/'+r['case']:[k for k,v in r['checks'].items() if not v] for r in all_results if not r['passed']}}))

if __name__=='__main__':main()
