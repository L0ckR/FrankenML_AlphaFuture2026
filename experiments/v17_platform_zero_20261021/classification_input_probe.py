import sys,json,hashlib,tempfile
from pathlib import Path
import numpy as np
import pandas as pd
version=sys.argv[1]
import zipfile
_source=tempfile.TemporaryDirectory(prefix='frankenml_archive_probe_')
_archive=Path(__file__).resolve().parents[2]/'submissions'/f'frankenml_solution_{version}_flat.zip'
with zipfile.ZipFile(_archive) as _zip:
    for _name in _zip.namelist():
        if Path(_name).name != _name:
            raise ValueError('Expected flat audited archive')
        (Path(_source.name)/_name).write_bytes(_zip.read(_name))
sys.path.insert(0,_source.name)
from frankenml_data import load_task,make_split
from frankenml_metrics import write_submission,score_predictions
from frankenml_config import Config
from frankenml_search import ExperimentGraph
root=Path(__file__).resolve().parents[2]
task=load_task(root/'official/classification_task.md');train_idx,valid_idx,split=make_split(task,seed=2026)
config=Config.from_env()
with tempfile.TemporaryDirectory(prefix='frankenml_csv_probe_') as td:
 task.output_path=Path(td)/'submission.csv';pred=np.eye(len(task.classes))[np.arange(len(task.X_test))%len(task.classes)]
 write_submission(task,pred,task.output_path)
 frame=pd.read_csv(task.output_path,keep_default_na=False,dtype=str)
 expected=np.asarray(task.classes)[np.arange(len(task.X_test))%len(task.classes)]
 csv_hash=hashlib.sha256(task.output_path.read_bytes()).hexdigest()
 summary={'version':version,'task_type':task.task_type,'metric':task.metric,'target':task.target,'id_columns':task.id_columns,'classes':task.classes,'output_kind':task.output_kind,'shape_train':task.X.shape,'shape_test':task.X_test.shape,'feature_names':list(task.X.columns),'dtypes':task.X.dtypes.astype(str).to_dict(),'text_columns':task.profile.get('text_columns',[]),'y_hash':hashlib.sha256(task.y.tobytes()).hexdigest(),'split':split,'train_idx_hash':hashlib.sha256(train_idx.tobytes()).hexdigest(),'valid_idx_hash':hashlib.sha256(valid_idx.tobytes()).hexdigest(),'prediction_columns':list(frame.columns),'prediction_rows':len(frame),'label_mapping_correct':bool(np.array_equal(frame['attack_cat'].to_numpy(),expected)),'id_order_correct':bool(np.array_equal(frame['id'].to_numpy(),task.sample_submission['id'].astype(str).to_numpy())),'synthetic_csv_sha256':csv_hash,'config':config.__dict__,'categorical_shift':task.profile.get('shift',{}).get('categorical')}
 out=root/'experiments/v17_platform_zero_20261021';out.mkdir(parents=True,exist_ok=True);(out/f'classification_{version}_parse_probe.json').write_text(json.dumps(summary,indent=2,ensure_ascii=False))
 print(json.dumps({k:v for k,v in summary.items() if k not in {'feature_names','dtypes','config','categorical_shift'}},ensure_ascii=False))
