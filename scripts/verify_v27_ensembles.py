#!/usr/bin/env python3
"""Exact-source V27 worker smoke on synthetic data with kernel network denial.

No provider credentials, API requests, external datasets or quality evaluation.
Receipts distinguish a development source copy from a SHA-bound release ZIP.
Every destination is exclusive; previous verification artifacts are immutable.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import zipfile


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path, obj):
    Path(path).write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


PREFIX = r'''
import hashlib, json, os, socket, sys
from pathlib import Path
from frankenml_sandbox import _deny_network_and_process_inspection
_deny_network_and_process_inspection()
try:
    socket.socket(socket.AF_INET, socket.SOCK_STREAM)
except PermissionError:
    pass
else:
    raise AssertionError("OS network denial was not installed")
assert not any("API_KEY" in key or key in {"OPENAI_BASE_URL","OPENAI_MODEL"} for key in os.environ)
print("V27_KERNEL_NETWORK_DENY=verified", flush=True)
'''


IMPORTS = PREFIX + r'''
import importlib
from dataclasses import asdict
package, output = Path(sys.argv[1]), Path(sys.argv[2])
names = sorted(path.stem for path in package.glob("*.py"))
for name in names:
    module = importlib.import_module(name)
    assert Path(module.__file__).resolve() == package / (name + ".py"), name
from frankenml_config import Config
from frankenml_context_budget import ContextBudget
declared, actual = Config(), Config.from_env()
assert (declared.seconds,declared.threads,declared.memory_mb)==(10620,8,32768)
assert declared.llm and declared.refit and declared.llm_execution=="async"
assert actual.budget_mode=="time" and actual.llm_execution=="async"
assert actual.max_trials==10000 and actual.max_secondary_fits==40000
budget = ContextBudget.from_env()
assert budget.window_tokens==65536 and budget.reply_reserve_tokens==8192
assert budget.explicit_char_cap is None
output.write_text(json.dumps({"passed":True,"kernel_network_denied":True,
    "imports":names,"declared_defaults":asdict(declared),
    "environment_defaults":asdict(actual),"context_budget":budget.summary()},indent=2))
'''


WORKER = PREFIX + r'''
import copy, pickle
import numpy as np
import pandas as pd
work, package, task, variant, phase = Path(sys.argv[1]), sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5]
method = "blend" if variant in {"blend","oof_blend"} else "stack"
uses_oof = variant in {"stack","oof_blend"}
fault = sys.argv[6] == "1"
if fault:
    import threadpoolctl
    def fail_native_control(*args,**kwargs):
        raise AttributeError("synthetic native controller unavailable")
    threadpoolctl.threadpool_limits=fail_native_control
from frankenml_candidates import normalize_ensemble_spec
from frankenml_stacking import pack_ensemble_views
from frankenml_models import predict_bundle
from frankenml_worker import main
rng=np.random.default_rng(20261027)
X=pd.DataFrame({"x":rng.normal(size=108),"z":rng.normal(size=108),
                "category":pd.Categorical(np.tile(["a","b","c"],36))})
X.loc[::17,"z"]=np.nan
# Only these first 84 rows ever receive targets. Test/confirmation outcomes
# are deliberately not generated; their features are prediction-only.
if task=="classification":
    labels=np.tile([0,1,2],28)
    X.loc[:83,"x"]=labels+rng.normal(0,.12,84)
else:
    labels=2*X.x.to_numpy()[:84]-.4*X.z.fillna(0).to_numpy()[:84]
members=[]
for identifier,amount in (("small",.2),("large",8.)):
    params=({"alpha":amount} if task=="regression" else
            {"C":amount,"solver":"lbfgs","max_iter":1000,"tol":1e-5})
    members.append({"trial_id":identifier,"recipe":{"family":"linear","params":params,
        "features":{},"class_weight_power":0.,"target_transform":"none"}})
if variant=="blend":
    code="def transform(train, valid, test):\n    raise AssertionError('must never execute in trusted worker')\n"
    members[0]["recipe"].update(feature_code=code,feature_code_sha256=hashlib.sha256(code.encode()).hexdigest())
    spec={"method":"blend","members":members,"weights":[.3,.7]}
elif variant=="oof_blend":
    spec={"method":"blend","weight_mode":"oof","folds":3,"members":members,"weights":[.3,.7]}
else:
    spec={"method":"stack","members":members,"folds":3,
        "meta":{"kind":"ridge","alpha":.2} if task=="regression" else {"kind":"logistic","C":1.}}
spec=normalize_ensemble_spec(spec,task_type=task)
views=[]
for member in spec["members"]:
    frame=X.copy()
    if member["recipe"].get("feature_code"):
        # Stand-in for already isolated Engine feature generation. The code
        # above is intentionally unexecutable and is stripped before worker.
        frame["materialized_square"]=frame.x**2
    views.append(frame)
    member["recipe"].pop("feature_code",None)
assert not any(member["recipe"].get("feature_code") for member in spec["members"])
packed=pack_ensemble_views(X,views)
train_rows=72 if phase=="primary" else 84
data={"X_train":packed.iloc[:train_rows],"y_train":labels[:train_rows],
    "X_valid":packed.iloc[72:84] if phase=="primary" else None,
    "y_valid":labels[72:84] if phase=="primary" else None,
    "X_test":packed.iloc[84:102],"X_confirmation":packed.iloc[102:]}
assert "y_confirmation" not in data
(work/"input.pkl").write_bytes(pickle.dumps(data,protocol=pickle.HIGHEST_PROTOCOL))
request={"work_dir":str(work),"package_root":package,"threads":1,"task_type":task,
    "metric":"macro_f1" if task=="classification" else "rmse","n_classes":3 if task=="classification" else 0,
    "candidate":{"family":"llm_ensemble","params":{},"features":{},"target_transform":"none","ensemble":spec},
    "seed":20261027,"max_seconds":18,"save_model":True,"toolkit_enabled":True}
(work/"request.json").write_text(json.dumps(request))
inputs={name:hashlib.sha256((work/name).read_bytes()).hexdigest() for name in ("input.pkl","request.json")}
(work/"input_manifest.json").write_text(json.dumps({"before_fit":True,"sha256":inputs}))
main(work/"request.json")
report=json.loads((work/"result.json").read_text())
meta=report["metadata"]
assert report["actual_training_rows"]==train_rows
assert report["actual_training_target_rows"]==train_rows
assert report["actual_validation_rows"]==(12 if phase=="primary" else 0)
assert report["actual_test_rows"]==18 and report["actual_confirmation_rows"]==6
assert meta["fit_capacity_complete"] and not meta["cooperative_deadline_reached"]
assert not meta["oof_validation_labels_used_for_base_fit"] and not meta["primary_validation_labels_used_for_fit"]
assert meta["actual_full_base_fits"]==2
assert meta["actual_base_fits"]==(8 if uses_oof else 2)
assert meta["actual_meta_fits"]==int(method=="stack")
if uses_oof:
    assert meta["actual_oof_base_fits"]==6 and meta["oof_fold_count"]==3
    assert meta["oof_complete"] and meta["oof_rows"]==train_rows
    assert meta["oof_coverage_fraction"]==1.
    assert meta["oof_plan"]["covered_indices"]==list(range(train_rows))
    if method=="stack":
        assert meta["meta_training_rows"]==train_rows
        assert meta["meta_preprocessing"]=="standard_scaler_fit_on_covered_oof_rows_only"
    else:
        assert meta["weight_training_rows"]==train_rows and meta["actual_weight_optimizations"]==1
        assert meta["oof_fit_score_scope"]=="adaptive_training_oof_not_independent_validation"
        learned=np.asarray(meta["learned_weights"])
        assert np.isfinite(learned).all() and (learned>=0).all() and np.isclose(learned.sum(),1.)
assert all(record["training_rows"]==train_rows for record in meta["base_fit_records"] if record["phase"]=="full_base")
assert all(not record["validation_labels_used"] for record in meta["base_fit_records"])
if fault:
    assert report["thread_control"]["native_control_failures"]>=3
model=pickle.loads((work/"model.pkl").read_bytes())
with np.load(work/"predictions.npz",allow_pickle=False) as predictions:
    for key,frame in (("test_pred",data["X_test"]),("confirmation_pred",data["X_confirmation"])):
        value=predictions[key]
        assert np.isfinite(value).all()
        assert value.shape==((len(frame),3) if task=="classification" else (len(frame),))
        if task=="classification":
            np.testing.assert_allclose(value.sum(axis=1),1.,atol=1e-10)
        np.testing.assert_allclose(predict_bundle(model,frame),value,atol=1e-12,rtol=1e-12)
    if phase=="primary":
        assert len(predictions["valid_pred"])==12
        np.testing.assert_allclose(predict_bundle(model,data["X_valid"]),predictions["valid_pred"],atol=1e-12,rtol=1e-12)
    else:
        assert "valid_pred" not in predictions.files
assert inputs=={name:hashlib.sha256((work/name).read_bytes()).hexdigest() for name in inputs}
summary={"passed":True,"kernel_network_denied":True,"task_type":task,"method":method,"variant":variant,"phase":phase,
    "training_rows":train_rows,"validation_rows":report["actual_validation_rows"],"test_rows":18,"confirmation_rows":6,
    "prediction_only_confirmation":True,"pickle_roundtrip_verified":True,"all_base_fits_complete":True,
    "actual_base_fits":meta["actual_base_fits"],"actual_oof_base_fits":meta["actual_oof_base_fits"],
    "actual_full_base_fits":meta["actual_full_base_fits"],"actual_meta_fits":meta["actual_meta_fits"],
    "actual_weight_optimizations":meta["actual_weight_optimizations"],"weight_mode":meta["weight_mode"],
    "oof_rows":meta["oof_rows"],"oof_plan_hash":meta["oof_plan_hash"],
    "native_controller_fault_injected":fault,"thread_control":report["thread_control"],
    "fit_seconds":report["fit_seconds"],"input_sha256":inputs,"api_calls":0,"quality_scored":False}
(work/"verified.json").write_text(json.dumps(summary,indent=2))
'''


def launch(program, arguments, work, environment, *, timeout=25):
    start = time.monotonic()
    log = work / "launch.log"
    with log.open("w") as stream:
        process = subprocess.Popen([sys.executable, "-u", "-c", program, *map(str, arguments)],
            cwd=work, env=environment, stdout=stream, stderr=subprocess.STDOUT, start_new_session=True)
        expired = False
        try:
            code = process.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            expired = True
            os.killpg(process.pid, signal.SIGKILL)
            code = process.wait()
    return {"passed": code == 0 and not expired, "returncode": code,
        "timeout": expired, "wall_seconds": time.monotonic() - start,
        "program_sha256": hashlib.sha256(program.encode()).hexdigest(),
        "log": str(log), "log_sha256": sha(log)}


def verify(args):
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    receipt = {"schema_version": 1, "passed": False, "created_at_unix": time.time(),
        "scope": "exact-source synthetic ensemble worker functional smoke; no quality or platform claim",
        "verifier_sha256": sha(__file__), "api_calls": 0, "external_data_read": False,
        "test_or_confirmation_targets_generated": False, "attempts": [],
        "resource_scope": {"cpu_affinity": [args.cpu], "threads": 1, "nice_increment": 19,
                           "per_fit_worker_seconds": 18, "per_child_hard_seconds": 25}}
    try:
        if args.archive:
            if not args.sha256 or sha(args.archive) != args.sha256:
                raise ValueError("Archive SHA does not match the supplied release identity")
            with zipfile.ZipFile(args.archive) as archive:
                names = archive.namelist()
                if (len(names) != len(set(names)) or archive.testzip() is not None
                        or not all(Path(n).name == n and "\\" not in n and n.endswith(".py") for n in names)):
                    raise ValueError("Release must be CRC-valid, flat Python-only with unique members")
                release = {name: archive.read(name) for name in names}
            receipt.update(source_kind="sha_bound_archive", archive=str(args.archive.resolve()),
                           archive_sha256=args.sha256, archive_crc_flat_python_only=True)
        else:
            if args.sha256:
                raise ValueError("--sha256 is only valid with --archive")
            release = {p.name: p.read_bytes() for p in sorted(args.source.glob("*.py"))}
            receipt.update(source_kind="development_source_snapshot", source_directory=str(args.source.resolve()))
        needed = {"solution.py", "frankenml_worker.py", "frankenml_models.py", "frankenml_stacking.py", "frankenml_oof.py"}
        if not needed <= release.keys():
            raise ValueError("Required ensemble release modules are missing")
        package = output / "package"
        package.mkdir()
        for name, blob in release.items():
            (package / name).write_bytes(blob)
        receipt["source_sha256"] = {name: hashlib.sha256(blob).hexdigest() for name, blob in release.items()}
        if hasattr(os, "sched_setaffinity"):
            os.sched_setaffinity(0, {args.cpu})
        os.nice(19)
        environment = {key: os.environ[key] for key in ("PATH", "LANG", "LC_ALL", "LD_LIBRARY_PATH") if key in os.environ}
        environment.update(PYTHONPATH=str(package), PYTHONDONTWRITEBYTECODE="1",
            OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", NUMEXPR_NUM_THREADS="1")
        imports = output / "imports"
        imports.mkdir()
        imported = launch(IMPORTS, [package, imports / "verified.json"], imports, environment)
        imported["kind"] = "imports_defaults"
        receipt["attempts"].append(imported)
        if not imported["passed"]:
            raise RuntimeError("Fresh imports/defaults failed; see imports/launch.log")
        imported["verified"] = json.loads((imports / "verified.json").read_text())
        for method, task in (("stack", "regression"), ("stack", "classification"), ("blend", "regression"), ("oof_blend", "regression")):
            for phase in ("primary", "full_refit"):
                work = output / f"{method}_{task}_{phase}"
                work.mkdir()
                fault = method == "blend" and phase == "primary"
                current = launch(WORKER, [work, package, task, method, phase, int(fault)], work,
                    dict(environment, FRANKEN_LLM="0", TMPDIR=str(work)))
                current.update(kind="ensemble_worker", method=method, task_type=task, phase=phase)
                if current["passed"]:
                    current["verified"] = json.loads((work / "verified.json").read_text())
                receipt["attempts"].append(current)
        for method, task in (("stack", "regression"), ("stack", "classification"), ("oof_blend", "regression")):
            pair = [r for r in receipt["attempts"] if r.get("method") == method and r.get("task_type") == task]
            if all(r["passed"] for r in pair):
                if pair[0]["verified"]["oof_plan_hash"] == pair[1]["verified"]["oof_plan_hash"]:
                    raise AssertionError("Full refit reused its primary OOF plan instead of reconstructing it")
        receipt["source_unchanged"] = all((package / name).read_bytes() == blob for name, blob in release.items())
        receipt["archive_unchanged"] = sha(args.archive) == args.sha256 if args.archive else None
        receipt["passed"] = bool(len(receipt["attempts"]) == 9 and all(r["passed"] for r in receipt["attempts"])
                                 and receipt["source_unchanged"] and receipt["archive_unchanged"] is not False)
    except Exception as exc:
        receipt["failure"] = {"type": type(exc).__name__, "message": str(exc)}
    finally:
        receipt["finished_at_unix"] = time.time()
        receipt["artifact_sha256"] = {str(p.relative_to(output)): sha(p) for p in sorted(output.rglob("*"))
            if p.is_file() and p.name not in {"verification.json", "verification.sha256"}}
        write(output / "verification.json", receipt)
        (output / "verification.sha256").write_text(sha(output / "verification.json") + "\n")
    print(json.dumps({"passed": receipt["passed"], "receipt": str(output / "verification.json"),
                      "attempts": len(receipt["attempts"]), "receipt_sha256": sha(output / "verification.json")}))
    return 0 if receipt["passed"] else 1


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--archive", type=Path)
    source.add_argument("--source", type=Path)
    parser.add_argument("--sha256")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cpu", type=int, default=1)
    raise SystemExit(verify(parser.parse_args()))
