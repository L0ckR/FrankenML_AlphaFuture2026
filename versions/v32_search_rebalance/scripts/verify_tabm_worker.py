#!/usr/bin/env python3
"""Verify optional TabM in an exact extracted package under real worker limits.

Use an already provisioned CPU torch environment. No downloads, installation,
API calls, benchmark rows or outer labels are used. The package is read-only;
the requested output directory must not already exist.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import pickle
import sys
import time


WORKER_PROGRAM = r'''
import json, socket, sys
from pathlib import Path
from frankenml_sandbox import _deny_network_and_process_inspection
_deny_network_and_process_inspection()
try:
    socket.socket(socket.AF_INET, socket.SOCK_STREAM)
except PermissionError:
    pass
else:
    raise AssertionError("Network denial not active before optional-runtime import")
from frankenml_worker import main
request_path=Path(sys.argv[1])
main(request_path)
work=request_path.parent
report=json.loads((work/"result.json").read_text())
assert report["isolation"]["filesystem_isolated"] is True
assert report["isolation"]["network_isolated"] is True
import pickle
import numpy as np
from frankenml_models import predict_bundle
model=pickle.loads((work/"model.pkl").read_bytes())
data=pickle.loads((work/"input.pkl").read_bytes())
with np.load(work/"predictions.npz",allow_pickle=False) as predictions:
    for key,frame in (("test_pred","X_test"),("valid_pred","X_valid"),("confirmation_pred","X_confirmation")):
        if data.get(frame) is None:
            assert key not in predictions
            continue
        actual=predictions[key]
        assert len(actual)==len(data[frame]) and np.isfinite(actual).all()
        np.testing.assert_allclose(predict_bundle(model,data[frame]),actual,rtol=1e-7,atol=1e-7)
        if model.task_type=="classification":
            assert actual.shape[1]==3
            np.testing.assert_allclose(actual.sum(axis=1),1.,atol=1e-6)
assert "y_confirmation" not in data
(work/"verification.json").write_text(json.dumps({"passed":True,"kernel_network_denied":True,
 "filesystem_isolated":True,"serialized_predictions_equal":True,
 "actual_training_rows":report["actual_training_rows"],"actual_validation_rows":report["actual_validation_rows"],
 "actual_confirmation_rows":report["actual_confirmation_rows"],"best_iteration":report["best_iteration"],
 "tabm":report["metadata"]["tabm"]},indent=2))
'''


def write(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--package", type=Path, required=True, help="Flat extracted ZIP directory, or a source directory")
    parser.add_argument("--output", type=Path, required=True, help="New verification artifact directory")
    args = parser.parse_args()
    package, output = args.package.resolve(), args.output.resolve()
    if not (package / "frankenml_worker.py").is_file():
        raise ValueError("--package must contain the flat frankenml_worker.py module")
    output.mkdir(parents=True, exist_ok=False)
    sys.path.insert(0, str(package))
    import numpy as np
    import pandas as pd
    from frankenml_sandbox import start_process, _wait_process
    from frankenml_tabm import require_torch
    torch = require_torch()
    rng = np.random.default_rng(20261023)
    frame = pd.DataFrame({"x": rng.normal(size=96), "z": rng.normal(size=96),
        "category": ["a", "b", None, "c"] * 24})
    frame.loc[3, "x"] = np.nan
    frame.loc[90:, "category"] = "unseen_test_category"
    targets = {"regression": np.exp(2 + .2 * frame.z.to_numpy()),
        "classification": np.where(frame.z.to_numpy() > 0., 2, 0)}
    targets["classification"][64] = 1  # A validation class absent in the primary training fold.
    common = {"k": 2, "d_block": 8, "n_blocks": 1, "batch_size": 16,
        "prediction_batch_size": 8, "max_epochs": 3, "patience": 2, "numeric_transform": "standard"}
    cases = []

    def run_case(task, stage, epochs=None):
        work = output / (task + "_" + stage)
        work.mkdir()
        full = stage == "full_refit"
        train_end = 80 if full else 64
        payload = {"X_train": frame.iloc[:train_end], "y_train": targets[task][:train_end],
            "X_valid": None if full else frame.iloc[64:80], "X_test": frame.iloc[80:92],
            "X_confirmation": frame.iloc[92:]}
        if stage == "primary":
            payload["y_valid"] = targets[task][64:80]
        params = {**common, **({"max_epochs": epochs} if epochs is not None else {})}
        request = {"work_dir": str(work), "package_root": str(package), "threads": 1,
            "task_type": task, "metric": "log_loss" if task == "classification" else "rmse",
            "n_classes": 3 if task == "classification" else 0, "seed": 20261023,
            "max_seconds": 15., "save_model": True,
            "candidate": {"family": "tabm", "params": params, "features": {},
                "target_transform": "log1p" if task == "regression" else "none"}}
        (work / "input.pkl").write_bytes(pickle.dumps(payload, protocol=pickle.HIGHEST_PROTOCOL))
        write(work / "request.json", request)
        started = time.monotonic()
        outcome = _wait_process(start_process([sys.executable, "-B", "-c", WORKER_PROGRAM,
            str(work / "request.json")], work, package, deadline=started + 25.,
            threads=1, memory_mb=2048))
        write(work / "process.json", outcome)
        if outcome["returncode"] != 0 or outcome["status"] != "ok":
            raise RuntimeError(f"{task}/{stage} failed: {outcome['status']}: {outcome['stderr_tail'][-3000:]}")
        verified = json.loads((work / "verification.json").read_text())
        metadata = verified["tabm"]
        assert metadata["model"] == "TabM" and metadata["neural_model_trained"] is True
        assert metadata["device"] == "cpu" and metadata["no_runtime_downloads"] is True
        assert metadata["preprocessing"]["fit_rows_source"] == "training_only"
        if stage == "primary":
            assert metadata["validation_labels_used"] is True and metadata["valid_rows"] == 16
            assert metadata["best_epoch"] == verified["best_iteration"]
        else:
            assert metadata["validation_labels_used"] is False and metadata["valid_rows"] == 0
            assert metadata["fixed_epochs_requested"] == epochs
            assert metadata["epochs_completed"] == epochs and metadata["best_epoch"] == epochs
            assert metadata["stop_reason"] == "fixed_epochs_completed"
        if task == "classification":
            assert metadata["classes"] == [0, 1, 2]
        cases.append({"task": task, "stage": stage, "passed": True,
            "best_iteration": verified["best_iteration"], "peak_rss_mb": outcome["peak_rss_mb"],
            "elapsed_seconds": outcome["elapsed_seconds"], "process_limits": {"seconds": 25., "memory_mb": 2048, "threads": 1},
            "kernel_network_denied": True, "filesystem_isolated": True, "serialized_predictions_equal": True})
        return verified["best_iteration"]

    for task in ("regression", "classification"):
        best_epoch = run_case(task, "primary")
        run_case(task, "full_refit", best_epoch)
        run_case(task, "oof_no_validation_labels", 2)
    report = {"passed": True, "scope": "synthetic optional TabM worker contracts; no quality benchmark",
        "package": str(package), "python": sys.executable, "torch_version": torch.__version__, "cases": cases,
        "source_sha256": {name: hashlib.sha256((package / name).read_bytes()).hexdigest()
            for name in ("frankenml_tabm.py", "frankenml_tabm_vendor.py", "frankenml_models.py", "frankenml_worker.py")}}
    write(output / "verification.json", report)
    print(json.dumps({"passed": True, "cases": len(cases), "output": str(output)}))


if __name__ == "__main__":
    main()
