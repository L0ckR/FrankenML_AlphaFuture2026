"""No fits/API/outer scoring: exercise saved publication and LLM-event schemas."""
import json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'scripts'))
import run_v26_comparison as r
_,base=r.helpers();manifest=r.read(ROOT/'experiments/v25_subset_20261022/data_manifest.json')
paths={
'v19_runtimefix':'experiments/v19_rev1_toolkit_full_budget_20261022/arms/toolkit_on/runs/adaptive/original_classification_shift/task',
'v22':'experiments/v22_full_budget_20261022/runs/current_llm/original_classification_shift/task',
'v25_control':'experiments/v25_subset_20261022/comparison_context64k_integrated/runs/subset_v25/original_classification_shift/task'}
rows=[]
for arm,value in paths.items():
 task=(ROOT/value).resolve();report=r.read(task/'frankenml_report.json');runtime=r.read(task/'frankenml_runtime.json');work=base.safe_work(report,task)
 trials=r.read(work/'trials.json');events=base.legacy.jsonl(work/'llm_events.jsonl')
 audit=base.evidence.audit_llm(report,trials,events,'adaptive',eligible=True)
 treatment=r.treatment_audit(trials,events,audit)
 publication=r.publication_audit(task,work,report,runtime,{'metadata':manifest['cases']['original_classification_shift']['metadata']})
 row={'arm':arm,'task':str(task),'report_sha256':r.sha(task/'frankenml_report.json'),'llm_audit_passed':audit['passed'],'trained_llm_trials':audit['trained_llm_trials'],'treatment':treatment,'publication':publication}
 rows.append(row)
 print(json.dumps({'arm':arm,'llm_integrity':audit['passed'],'trained':audit['trained_llm_trials'],'treatment':treatment['passed'],'feedback_cycles':len(treatment['feedback_cycles']),'publication':publication['passed'],'publication_errors':publication['errors']}))
output=Path(sys.argv[1])
with output.open('x') as f:json.dump({'rows':rows,'runner_sha256':r.sha(r.__file__),'new_models':0,'provider_calls':0,'outer_labels_or_prediction_arrays_read':False,'scores_recomputed':False},f,indent=2);f.write('\n')
assert all(row['llm_audit_passed'] and row['treatment']['passed'] and row['publication']['passed'] for row in rows)
