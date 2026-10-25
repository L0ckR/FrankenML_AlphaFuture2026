"""Check the exact runtime-fixed ZIP, including real native-control failures.

All task data are synthetic. No provider calls or benchmark evaluator reads.
"""
from __future__ import annotations
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import zipfile

ROOT = Path(__file__).resolve().parents[1]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def verify(archive, original, destination):
    destination.mkdir(parents=True, exist_ok=False)
    evidence = {"archive": str(archive), "sha256": sha(archive), "source_sha256": sha(original),
                "api_calls": 0, "outer_labels_read": False, "checks": [], "attempts": []}
    for name, path in (("original", original), ("fixed", archive)):
        target = destination / name
        target.mkdir()
        with zipfile.ZipFile(path) as z:
            assert z.testzip() is None
            assert len(z.namelist()) == len(set(z.namelist()))
            assert all('/' not in n and '\\' not in n and not z.getinfo(n).is_dir() for n in z.namelist())
            z.extractall(target)
            if name == 'fixed':
                evidence['root_file_count'] = len(z.namelist())
                assert z.read('requirements.txt') == (ROOT/'official/requirements.txt').read_bytes()
    evidence['checks'].append('flat_crc_and_unchanged_requirements')
    env = {key: os.environ[key] for key in ('PATH','LANG','LC_ALL','LD_LIBRARY_PATH') if key in os.environ}
    env.update(OPENBLAS_NUM_THREADS='8', OMP_NUM_THREADS='8', MKL_NUM_THREADS='8',
               NUMEXPR_NUM_THREADS='8', PYTHONDONTWRITEBYTECODE='1', FRANKEN_LLM='0')
    imports = ('import importlib,pathlib,json; '
               '[importlib.import_module(p.stem) for p in pathlib.Path(".").glob("frankenml_*.py")]; '
               'from frankenml_config import Config; c=Config.from_env(); '
               'assert c.threads==8 and c.seconds==10620; '
               'print(json.dumps({"threads":c.threads,"memory_mb":c.memory_mb,"seconds":c.seconds}))')
    result = subprocess.run([sys.executable,'-c',imports], env=env, cwd=destination/'fixed',
                            capture_output=True,text=True,timeout=40)
    (destination/'imports.log').write_text(result.stdout+result.stderr)
    assert result.returncode == 0, result.stderr[-2000:]
    evidence['defaults'] = json.loads(result.stdout.splitlines()[-1])
    evidence['checks'].append('fresh_process_imports_and_defaults')
    fault_program = r'''
import json, pickle, sys, os
from pathlib import Path
import numpy as np
import pandas as pd
import threadpoolctl
def broken(*args, **kwargs):
    raise AttributeError("simulated native thread-limit initialization failure")
threadpoolctl.threadpool_limits = broken
from frankenml_worker import main
work,package,kind = Path(sys.argv[1]),sys.argv[2],sys.argv[3]
rng=np.random.default_rng(20261022)
x=pd.DataFrame({"x":rng.normal(size=180),"category":["a","b","c"]*60})
y=(x.x.to_numpy()>0).astype(int) if kind=="classification" else 3*x.x.to_numpy()
payload={"X_train":x.iloc[:120],"y_train":y[:120],"X_valid":x.iloc[120:150],"y_valid":y[120:150],"X_test":x.iloc[150:]}
(work/'input.pkl').write_bytes(pickle.dumps(payload))
request={"work_dir":str(work),"package_root":package,"threads":8,"task_type":kind,
"metric":"macro_f1" if kind=="classification" else "rmse","n_classes":2 if kind=="classification" else 0,
"candidate":{"family":"catboost","params":{"iterations":20,"depth":3}},"seed":20261022,"max_seconds":20,"save_model":False}
(work/'request.json').write_text(json.dumps(request))
main(work/'request.json')
report=json.loads((work/'result.json').read_text())
assert report['best_iteration']>0 and report['thread_control']['native_control_failures']>=2
with np.load(work/'predictions.npz') as p:
    assert len(p['test_pred'])==30 and np.isfinite(p['test_pred']).all()
'''
    for release, kind in [('original','regression'),('fixed','regression'),('fixed','classification')]:
        work = destination / f'fault_{release}_{kind}'
        work.mkdir()
        package = destination / release
        started = time.monotonic()
        result = subprocess.run([sys.executable,'-c',fault_program,str(work),str(package),kind],
                                env=dict(env,PYTHONPATH=str(package),TMPDIR=str(work)),cwd=work,
                                capture_output=True,text=True,timeout=40)
        (work/'launch.log').write_text(result.stdout+result.stderr)
        evidence['attempts'].append({'kind':'injected_controller_failure','release':release,
                                    'task':kind,'returncode':result.returncode,
                                    'seconds':time.monotonic()-started})
        if release == 'original':
            assert result.returncode != 0 and 'simulated native thread-limit initialization failure' in result.stderr
        else:
            assert result.returncode == 0, result.stderr[-2500:]
    evidence['checks'].append('unpatched_fails_patched_real_regression_and_classification_train')
    spec = importlib.util.spec_from_file_location('generic_checks', ROOT/'scripts/check_generic_tasks.py')
    generic = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(generic)
    with zipfile.ZipFile(archive) as z:
        release = {name:z.read(name) for name in z.namelist()}
    for name, train, test, hidden_unused, metric in generic.generate_cases():
        if name == 'repeated_temporal':
            continue
        work = destination / ('entrypoint_'+name)
        generic.prepare(work,train,test,metric,release)
        launch_env = dict(env,FRANKEN_SECONDS='45',FRANKEN_MAX_TRIALS='3',FRANKEN_TRIAL_SECONDS='8',FRANKEN_REFIT='1')
        result = subprocess.run([sys.executable,'-u','solution.py','task.md'],cwd=work,env=launch_env,
                                capture_output=True,text=True,timeout=50)
        (work/'launch.log').write_text(result.stdout+result.stderr)
        runtime=json.loads((work/'frankenml_runtime.json').read_text())
        evidence['attempts'].append({'kind':'flat_entrypoint','task':name,'returncode':result.returncode,
                                    'runtime':runtime})
        assert result.returncode == 0, result.stderr[-2500:]
        assert runtime['submission_verified'] and runtime['submission_provenance']['full_refit_complete']
        assert runtime['training']['trials_successful'] >= 1
    evidence['checks'].append('flat_entrypoint_regression_and_classification_full_refit')
    evidence['passed']=True
    (destination/'verification.json').write_text(json.dumps(evidence,indent=2)+'\n')
    print(json.dumps({'passed':True,'archive_sha256':evidence['sha256'],
                      'evidence':str(destination/'verification.json'),'attempts':len(evidence['attempts'])}))


if __name__ == '__main__':
    verify(ROOT/'submissions/frankenml_solution_v19_rev1_runtimefix_flat.zip',
           ROOT/'submissions/frankenml_solution_v19_rev1_flat.zip',
           ROOT/'experiments/v19_rev1_runtimefix_release')
