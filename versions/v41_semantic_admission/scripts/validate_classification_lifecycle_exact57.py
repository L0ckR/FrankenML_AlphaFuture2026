"""Source-bound real classification fit/refit/publication; synthetic rows only."""
from pathlib import Path
import argparse
import hashlib
import importlib.util
import json
import os
import shutil
import sys
import time
import traceback
import zipfile

ROOT = Path(__file__).resolve().parents[3]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def pin(path):
    return {"path": str(Path(path).resolve()), "sha256": sha(path)}


def dump(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def main(args):
    out, source_input = Path(args.output).resolve(), None
    archive = Path(args.archive).resolve()
    assert sha(archive) == args.archive_sha256
    out.mkdir(exist_ok=False)
    source = out / "exact_zip"
    source.mkdir()
    with zipfile.ZipFile(archive) as z:
        names = z.namelist()
        assert len(names) == 57 and all(Path(n).name == n and n.endswith(".py") for n in names)
        z.extractall(source)
    hashes = {name: sha(source / name) for name in names}
    os.sched_setaffinity(0, {15})
    if os.getpriority(os.PRIO_PROCESS, 0) < 19:
        os.nice(19 - os.getpriority(os.PRIO_PROCESS, 0))
    for key in list(os.environ):
        if any(word in key.upper() for word in ("API_KEY", "AUTHORIZATION", "CREDENTIAL", "TOKEN")):
            os.environ.pop(key, None)
    os.environ.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1",
                      NUMEXPR_NUM_THREADS="1", PYTHONDONTWRITEBYTECODE="1", FRANKEN_LLM_TOOLKIT="1")
    helper = ROOT / "versions/v37_structured_transport/scripts/real_fit_validation.py"
    spec = importlib.util.spec_from_file_location("prior_real_fit_helper", helper)
    prior = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(prior)
    sys.path.insert(0, str(source))
    network = prior.shared.deny_network_keep_local_asyncio()
    recipes = [
        ("lightgbm_multiclass", {"family": "lightgbm", "params": {
            "n_estimators": 24, "num_leaves": 7, "objective": "multiclass"}}),
        ("lightgbm_ova", {"family": "lightgbm", "params": {
            "n_estimators": 24, "num_leaves": 7, "objective": "multiclassova"}})]
    started = time.monotonic()
    report = {"schema": "v41_classification_real_lifecycle_v1", "status": "FAIL",
        "source_input": None, "archive": pin(archive), "candidate_sha256": sha(archive), "source_sha256": hashes, "actor": prior.process_identity(os.getpid()),
        "cpu_pool": [15], "threads": 1, "priority_nice": 19, "network": network,
        "source": pin(__file__), "helpers": [pin(helper), pin(prior.shared.__file__), pin(prior.blend.__file__)],
        "predeclared_recipes": recipes, "cases": [], "api_calls": 0, "original_task_data_read": False,
        "external_data_read": False, "model_fit_kind": "real synthetic Engine worker then full refit and publication"}
    dump(out / "plan.json", report)
    plan_hash = sha(out / "plan.json")
    try:
        for name, recipe in recipes:
            report["cases"].append(prior.learner_case(out / name, name, "classification", recipe))
            print(json.dumps({"case": name, "status": "PASS", "wall_seconds": report["cases"][-1]["wall_seconds"]}), flush=True)
        assert {name: sha(source / name) for name in names} == hashes
        assert sha(out / "plan.json") == plan_hash
        report["status"] = "PASS"
    except Exception as error:
        report.update(error_type=type(error).__name__, error=str(error), traceback=traceback.format_exc())
        raise
    finally:
        fits = []
        for path in sorted(out.glob("*/task/frankenml_runs/*/**/evidence.json")):
            r = json.loads(path.read_text())
            if r.get("training_completed"):
                fits.append({**pin(path), "trial_id": r.get("trial_id"), "purpose": r.get("purpose"),
                    "family": r.get("candidate", {}).get("family"), "worker_started": r.get("worker_started"),
                    "actual_training_rows": r.get("actual_training_rows"), "elapsed_seconds": r.get("elapsed_seconds")})
        report.update(wall_seconds=time.monotonic()-started, real_worker_fits=fits,
            physical_base_fits=len(fits), full_refits=sum(r["purpose"] == "full_refit" for r in fits),
            evidence_files=[pin(out / "plan.json"), *[{"path": r["path"], "sha256": r["sha256"]} for r in fits]])
        prior.shared.write(out / "summary.json", report)
    print(json.dumps({"status": report["status"], "summary": pin(out / "summary.json"),
        "physical_base_fits": report["physical_base_fits"], "full_refits": report["full_refits"]}), flush=True)
    return 0 if report["status"] == "PASS" else 1


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--archive", required=True)
    parser.add_argument("--archive-sha256", required=True)
    parser.add_argument("--output", required=True)
    raise SystemExit(main(parser.parse_args()))
