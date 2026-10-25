#!/usr/bin/env python3
"""Verify one exact flat release using synthetic tasks under an OS network deny.

No model/API download, provider call, benchmark data or external test labels.
All generated labels belong to synthetic training rows; no quality is scored.
Never overwrite an earlier verification directory or mutate the archive.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import zipfile

ROOT = Path(__file__).resolve().parents[1]
REQUIREMENTS_SHA = "9173b0388532fbd2a709e4f4b3029e3b9ccab685fce43a85261ffa1ba95efbe6"


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


NETWORK_PREFIX = r'''
import json, os, socket, sys
from pathlib import Path
from frankenml_sandbox import _deny_network_and_process_inspection
_deny_network_and_process_inspection()
try:
    socket.socket(socket.AF_INET, socket.SOCK_STREAM)
except PermissionError:
    pass
else:
    raise AssertionError("Kernel network prohibition was not installed")
assert not any(k in os.environ for k in ("OPENAI_API_KEY", "OPENAI_BASE_URL", "OPENAI_MODEL"))
print("V30_OFFLINE_SOCKET_DENY=verified", flush=True)
'''

IMPORT_PROGRAM = NETWORK_PREFIX + r'''
import importlib, importlib.metadata
from dataclasses import asdict
package=Path(sys.argv[1])
names=sorted(p.stem for p in package.glob("*.py"))
for name in names:
    imported=importlib.import_module(name)
    assert Path(imported.__file__).resolve() == package / (name+".py")
from frankenml_config import Config
from frankenml_context_budget import ContextBudget
from frankenml_qwen_tokens import count_details, metadata
default, actual=Config(),Config.from_env()
assert (default.seconds,default.threads,default.memory_mb)==(10620,8,32768)
assert default.llm and default.refit and default.llm_execution=="sync"
assert (actual.seconds,actual.threads,actual.llm_execution)==(10620,8,"sync")
assert actual.llm and actual.refit and actual.budget_mode=="time"
assert actual.max_trials==10000 and actual.max_secondary_fits==40000
assert actual.primary_limit_source=="emergency" and actual.secondary_limit_source=="emergency"
context=ContextBudget.from_env()
assert context.window_tokens==65536 and context.reply_reserve_tokens==8192
assert context.explicit_char_cap is None
detail=count_details("Привет, offline Qwen! 中文\nprint(1 + 2)")
assert detail["tokens"]>0 and detail["exact"]
inventory={name:importlib.metadata.version(name) for name in
    ("numpy","pandas","scipy","scikit-learn","catboost","lightgbm","xgboost","threadpoolctl","openai","httpx","psutil","torch","sympy","networkx")}
Path(sys.argv[2]).write_text(json.dumps({"imports":names,"declared_defaults":asdict(default),
 "environment_defaults":asdict(actual),"context_budget":context.summary(),
 "tokenizer_metadata":metadata(),"tokenizer_probe":detail,"installed_runtime_versions":inventory,
 "kernel_network_denied":True},indent=2))
'''

FAULT_PROGRAM = NETWORK_PREFIX + r'''
import pickle
import numpy as np
import pandas as pd
import threadpoolctl
def fail_native_control(*args,**kwargs):
    raise AttributeError("synthetic native thread-limit initialization failure")
threadpoolctl.threadpool_limits=fail_native_control
from frankenml_worker import main
work,package,kind=Path(sys.argv[1]),sys.argv[2],sys.argv[3]
rng=np.random.default_rng(20261023)
x=pd.DataFrame({"x":rng.normal(size=150),"cat":["a","b","c"]*50})
y=(x.x.to_numpy()>0).astype(int) if kind=="classification" else 3*x.x.to_numpy()
data={"X_train":x.iloc[:90],"y_train":y[:90],"X_valid":x.iloc[90:110],
 "y_valid":y[90:110],"X_test":x.iloc[110:140],"X_confirmation":x.iloc[140:]}
(work/"input.pkl").write_bytes(pickle.dumps(data))
request={"work_dir":str(work),"package_root":package,"threads":2,"task_type":kind,
 "metric":"macro_f1" if kind=="classification" else "rmse","n_classes":2 if kind=="classification" else 0,
 "candidate":{"family":"catboost","params":{"iterations":12,"depth":2}},
 "seed":20261023,"max_seconds":15,"save_model":True}
(work/"request.json").write_text(json.dumps(request))
main(work/"request.json")
result=json.loads((work/"result.json").read_text())
assert result["best_iteration"]>0
assert result["thread_control"]["native_control_failures"]>=3
assert result["actual_training_rows"]==90 and result["actual_confirmation_rows"]==10
with np.load(work/"predictions.npz",allow_pickle=False) as p:
    assert len(p["test_pred"])==30 and np.isfinite(p["test_pred"]).all()
    assert len(p["confirmation_pred"])==10 and np.isfinite(p["confirmation_pred"]).all()
assert (work/"model.pkl").stat().st_size>0
(work/"verified.json").write_text(json.dumps({"passed":True,"kernel_network_denied":True,
 "thread_control":result["thread_control"],"best_iteration":result["best_iteration"],
 "actual_training_rows":90,"actual_confirmation_rows":10,"model_serialized":True}))
'''

ENTRY_PROGRAM = NETWORK_PREFIX + r'''
import runpy
sys.argv=[str(Path.cwd()/"solution.py"),str(Path.cwd()/"task.md")]
runpy.run_path(sys.argv[0],run_name="__main__")
'''

CHECK_PROGRAM = NETWORK_PREFIX + r'''
import numpy as np
import pandas as pd
from frankenml_data import load_task
from frankenml_ensemble import apply_postprocess
from frankenml_submission_state import file_sha256
task=load_task(Path.cwd()/"task.md")
runtime=json.loads(Path("frankenml_runtime.json").read_text())
report=json.loads(Path("frankenml_report.json").read_text())
directory=Path(report["run_directory"])
state=json.loads((directory/"submission_state.json").read_text())
selection=json.loads((directory/"selection.json").read_text())
assert runtime["exit_code"]==0 and runtime["returncode"]==0
assert runtime["submission_verified"] and runtime["submission_provenance"]["full_refit_complete"]
assert report["llm_enabled"] is False and report["llm_usage"]["calls"]==0
assert report["trials_successful"]>=1 and report["refits_successful"]>=1
assert state["source"]=="full_data_refit" and state["full_refit_complete"]
assert state["csv_sha256"]==file_sha256("submission.csv")
pred=pd.read_csv("submission.csv",dtype={"sample_key":str})
sample=pd.read_csv("data/sample_submission.csv",dtype={"sample_key":str})
assert list(pred)==["sample_key","outcome"] and pred.sample_key.tolist()==sample.sample_key.tolist()
blended=None
for member in selection["members"]:
    fit=directory/"refits"/("refit_"+member["trial_id"])
    evidence=json.loads((fit/"evidence.json").read_text())
    assert evidence["status"]=="ok" and evidence["training_completed"]
    assert evidence["refit_completion"]["complete"]
    assert evidence["actual_training_rows"]==len(task.X)
    assert evidence["actual_training_target_rows"]==len(task.y)
    assert evidence["actual_validation_rows"]==0
    with np.load(fit/"predictions.npz",allow_pickle=False) as values:
        component=values["test_pred"]*member["weight"]
        blended=component if blended is None else blended+component
blended=apply_postprocess(blended,selection.get("postprocess"))
assert np.isfinite(blended).all()
with np.load(directory/"final_test_predictions.npz",allow_pickle=False) as values:
    np.testing.assert_allclose(blended,values["test_pred"],atol=1e-12,rtol=1e-12)
if task.task_type=="classification":
    expected=np.asarray(task.classes)[blended.argmax(axis=1)].astype(str)
    assert pred.outcome.astype(str).tolist()==expected.tolist()
    np.testing.assert_allclose(blended.sum(axis=1),1.,atol=1e-10)
else:
    np.testing.assert_allclose(pred.outcome.to_numpy(dtype=float),blended,atol=1e-12,rtol=1e-12)
result={"passed":True,"kernel_network_denied":True,"no_external_quality_scored":True,
 "runtime_status":runtime["status"],"runtime_seconds":runtime["wall_seconds"],
 "threads":runtime["threads"],"affinity_cpus":runtime["affinity_cpus"],
 "trials_successful":report["trials_successful"],"refits_successful":report["refits_successful"],
 "api_calls":report["llm_usage"]["calls"],"postprocess":selection.get("postprocess"),
 "full_refit_complete":True,"csv_schema_order_class_mapping_verified":True,
 "weighted_refit_postprocess_matches_csv":True,"submission_sha256":state["csv_sha256"],
 "evidence_directory":str(directory)}
Path("verified.json").write_text(json.dumps(result,indent=2))
'''


def launch(program, arguments, cwd, env, label, *, timeout=45):
    started=time.monotonic()
    log=cwd/(label+".log")
    with log.open("w") as stream:
        process=subprocess.Popen([sys.executable,"-u","-c",program,*map(str,arguments)],
            cwd=cwd,env=env,stdout=stream,stderr=subprocess.STDOUT,start_new_session=True)
        timed_out=False
        try:
            code=process.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            timed_out=True
            # Workers have their own sessions. Capture descendants before
            # terminating the supervisor, then stop every owned process.
            import psutil
            try:
                children=psutil.Process(process.pid).children(recursive=True)
            except psutil.Error:
                children=[]
            for child in reversed(children):
                try: child.terminate()
                except psutil.Error: pass
            process.terminate()
            try: code=process.wait(timeout=2)
            except subprocess.TimeoutExpired:
                process.kill(); code=process.wait()
            for child in children:
                try:
                    if child.is_running(): child.kill()
                except psutil.Error: pass
    return {"label":label,"returncode":code,"timeout":timed_out,
            "wall_seconds":time.monotonic()-started,"log":str(log),"log_sha256":sha(log),
            "program_sha256":hashlib.sha256(program.encode()).hexdigest(),"passed":code==0 and not timed_out}


def prepare_task(work, release, kind):
    import numpy as np
    import pandas as pd
    work.mkdir(); (work/"data").mkdir()
    rng=np.random.default_rng(20261023)
    n=900
    x=rng.normal(size=(1000,3))
    frame=pd.DataFrame(x,columns=["x1","x2","x3"])
    frame.insert(0,"sample_key",[f"row_{i:06d}" for i in range(len(frame))])
    frame["category"]=np.asarray(["one","two","three"])[np.arange(len(frame))%3]
    frame.loc[np.arange(len(frame))%29==0,"x3"]=np.nan
    train,test=frame.iloc[:n].copy(),frame.iloc[n:].copy()
    # Generate training labels only. Test outcomes are deliberately never made.
    train["outcome"]=(np.asarray(["alpha","beta","gamma"])[np.where(x[:n,0]<-.4,0,
        np.where(x[:n,0]>.4,2,1))] if kind=="classification" else 2*x[:n,0]+x[:n,1]**2)
    train.to_csv(work/"data/train.csv",index=False)
    test.to_csv(work/"data/test.csv",index=False)
    sample=test[["sample_key"]].copy(); sample["outcome"]="alpha" if kind=="classification" else 0.
    sample.to_csv(work/"data/sample_submission.csv",index=False)
    dictionary=[]
    for col in train:
        dictionary.append({"feature":col,"role":"id" if col=="sample_key" else
            "target" if col=="outcome" else "feature","dtype":"category" if col=="category" or
            (col=="outcome" and kind=="classification") else "numeric"})
    pd.DataFrame(dictionary).to_csv(work/"data/data_dictionary.csv",index=False)
    contract=("Classification. Predict original string class labels, not probabilities. Primary metric: Macro F1."
        if kind=="classification" else "Regression. Predict values on original scale. Primary metric: RMSE.")
    (work/"task.md").write_text("# Synthetic offline entrypoint check\n"+contract+
        "\nTarget: `outcome`. Identifier: `sample_key`.\nInput files:\n"
        "- `data/train.csv`\n- `data/test.csv`\n- `data/data_dictionary.csv`\n"
        "- `data/sample_submission.csv`\nWrite `submission.csv`, exactly columns sample_key,outcome, "
        "matching test row order. Test targets are unavailable.\n")
    for name,blob in release.items(): (work/name).write_bytes(blob)
    return {str(p.relative_to(work)):sha(p) for p in [work/"task.md",*sorted((work/"data").glob("*.csv"))]}


def verify(archive, destination, expected_sha, cpu=15, *, imports_only=False):
    archive=archive.resolve(); destination=destination.resolve()
    if sha(archive)!=expected_sha: raise ValueError("Archive SHA differs from requested release")
    destination.mkdir(parents=True,exist_ok=False)
    evidence={"schema_version":1,"archive":str(archive),"archive_sha256":expected_sha,
        "verifier_sha256":sha(__file__),"scope":"synthetic offline functional checks, not quality or leaderboard evidence",
        "created_at_unix":time.time(),"api_calls":0,"outer_labels_read":False,
        "production_mutated":False,"checks":{},"attempts":[],"passed":False}
    try:
        with zipfile.ZipFile(archive) as z:
            names=z.namelist()
            expected_names={path.name for path in (ROOT/"src").glob("*.py")}
            assert set(names)==expected_names and len(names)==len(expected_names) and z.testzip() is None
            assert all(Path(name).name==name and "\\" not in name and name.endswith(".py") for name in names)
            release={name:z.read(name) for name in names}
        assert sha(ROOT/"requirements.txt")==sha(ROOT/"official/requirements.txt")==REQUIREMENTS_SHA
        evidence["checks"].update(flat_python_only_crc=True,official_requirements_unchanged=True)
        evidence["flat_python_files"]=len(names)
        evidence["requirements_sha256"]=REQUIREMENTS_SHA
        evidence["source_sha256"]={name:hashlib.sha256(blob).hexdigest() for name,blob in release.items()}
        package=destination/"package"; package.mkdir()
        for name,blob in release.items(): (package/name).write_bytes(blob)
        if hasattr(os,"sched_setaffinity"): os.sched_setaffinity(0,{cpu})
        os.nice(19)
        env={key:os.environ[key] for key in ("PATH","LANG","LC_ALL","LD_LIBRARY_PATH") if key in os.environ}
        env.update(PYTHONPATH=str(package),PYTHONDONTWRITEBYTECODE="1",OMP_NUM_THREADS="2",
                   OPENBLAS_NUM_THREADS="2",MKL_NUM_THREADS="2",NUMEXPR_NUM_THREADS="2")
        evidence["resource_scope"]={"cpu_affinity":[cpu],"fit_threads":2,"max_child_seconds":45,
                                     "entrypoint_seconds":120,"entrypoint_max_trials":12}
        result=launch(IMPORT_PROGRAM,[package,destination/"imports.json"],package,env,"imports")
        evidence["attempts"].append(result)
        if not result["passed"]: raise RuntimeError("Archive imports/defaults failed; see imports.log")
        evidence["defaults"]=json.loads((destination/"imports.json").read_text())
        if imports_only:
            evidence["scope"]="exact archive imports/defaults under kernel network deny; no model fitting or live API; not a full entrypoint/quality check"
            evidence["checks"].update(all_processes_passed=True,archive_unchanged=sha(archive)==expected_sha)
            evidence["passed"]=all(evidence["checks"].values())
            return 0 if evidence["passed"] else 1
        for kind in ("regression","classification"):
            work=destination/("thread_fault_"+kind); work.mkdir()
            local=dict(env,FRANKEN_LLM="0",TMPDIR=str(work))
            result=launch(FAULT_PROGRAM,[work,package,kind],work,local,"launch")
            result["task"]=kind; result["kind"]="forced_native_controller_failure"
            evidence["attempts"].append(result)
            if result["passed"]: result["verified"]=json.loads((work/"verified.json").read_text())
        for kind in ("regression","classification"):
            work=destination/("entrypoint_"+kind)
            inputs=prepare_task(work,release,kind)
            write(work/"synthetic_input_manifest.json",{"before_fit":True,"input_sha256":inputs})
            local=dict(env,PYTHONPATH=str(work),TMPDIR=str(work),FRANKEN_LLM="0",FRANKEN_SECONDS="120",
                FRANKEN_MAX_TRIALS="12",FRANKEN_TRIAL_SECONDS="8",FRANKEN_THREADS="2",
                FRANKEN_REFIT="1",FRANKEN_SEED="20261023",FRANKEN_MEMORY_MB="4096")
            result=launch(ENTRY_PROGRAM,[],work,local,"launch",timeout=135)
            result.update(task=kind,kind="exact_flat_entrypoint",input_sha256=inputs)
            evidence["attempts"].append(result)
            if result["passed"]:
                result["artifact_check"]=launch(CHECK_PROGRAM,[],work,local,"check",timeout=30)
                result["passed"]=result["artifact_check"]["passed"]
                if result["passed"]: result["verified"]=json.loads((work/"verified.json").read_text())
            result["source_unchanged"]=all((work/name).read_bytes()==blob for name,blob in release.items())
            result["inputs_unchanged"]=all(sha(work/name)==digest for name,digest in inputs.items())
            result["passed"] &= result["source_unchanged"] and result["inputs_unchanged"]
        evidence["checks"]["all_processes_passed"]=all(r["passed"] for r in evidence["attempts"])
        evidence["checks"]["archive_unchanged"]=sha(archive)==expected_sha
        evidence["passed"]=all(evidence["checks"].values())
    except Exception as exc:
        evidence["failure"]={"type":type(exc).__name__,"message":str(exc)}
    finally:
        evidence["finished_at_unix"]=time.time()
        evidence["artifact_sha256"]={str(p.relative_to(destination)):sha(p) for p in
            sorted(destination.rglob("*")) if p.is_file() and p.name not in {"verification.json","verification.sha256"}}
        write(destination/"verification.json",evidence)
        (destination/"verification.sha256").write_text(sha(destination/"verification.json")+"\n")
    print(json.dumps({"passed":evidence["passed"],"archive_sha256":expected_sha,
                      "evidence":str(destination/"verification.json"),"attempts":len(evidence["attempts"])}))
    return 0 if evidence["passed"] else 1


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive",type=Path,required=True)
    parser.add_argument("--sha256",required=True)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--cpu",type=int,default=15)
    parser.add_argument("--imports-only",action="store_true",
        help="Check exact package imports/defaults without fitting models while another benchmark is running")
    args=parser.parse_args()
    raise SystemExit(verify(args.archive,args.output,args.sha256,args.cpu,imports_only=args.imports_only))
