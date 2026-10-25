"""Trusted ML worker. Generated Python is never executed in this process.

    python -m frankenml_worker request.json

The planner can propose whitelisted model settings; the worker owns all training
and the parent owns scoring. Custom feature programs run in a separate process
with feature-only inputs, through sandbox.transform_features_isolated.
"""
from __future__ import annotations

import json
import os
import pickle
import sys
import time
import traceback
from pathlib import Path


def main(request_path: Path):
    request = json.loads(Path(request_path).read_text())
    toolkit_enabled = request.get("toolkit_enabled", True)
    if not isinstance(toolkit_enabled, bool):
        raise ValueError("Trusted toolkit_enabled must be Boolean")
    os.environ["FRANKEN_LLM_TOOLKIT"] = "1" if toolkit_enabled else "0"
    directory = Path(request["work_dir"]).resolve()
    started = time.monotonic()
    threads = int(request.get("threads", 8))
    from frankenml_threads import configure_thread_environment, safe_threadpool_limits, thread_control_diagnostics
    configure_thread_environment(threads)
    os.environ["MPLCONFIGDIR"] = str(directory / "mpl_config")
    from frankenml_sandbox import install_worker_isolation
    isolation = install_worker_isolation(directory, Path(request["package_root"]), generated_code=False)
    # Inputs come from the engine, not from generated code or a remote source.
    with (directory / "input.pkl").open("rb") as inp:
        data = pickle.load(inp)
    from frankenml_models import fit_predict, predict_bundle
    import numpy as np

    if data.get("X_confirmation") is not None:
        if request["task_type"] not in {"regression", "classification", "ranking"}:
            raise ValueError("Confirmation transport requires a supervised or ranking task")
        if "y_confirmation" in data:
            raise ValueError("Confirmation transport must not contain labels")
    from frankenml_preflight import AdmissionRejected, worker_admission
    from frankenml_journal import atomic_json
    admission_started = time.monotonic()
    try:
        with safe_threadpool_limits(limits=threads):
            admission = worker_admission(request, data)
    except AdmissionRejected as exc:
        import hashlib
        report = {"status": "rejected", "admission": exc.evidence,
            "preparation_completed": True, "training_started": False,
            "training_completed": False, "prediction_artifacts_created": False,
            "request_sha256": hashlib.sha256(Path(request_path).read_bytes()).hexdigest(),
            "worker_elapsed_seconds": time.monotonic() - started,
            "admission_seconds": time.monotonic() - admission_started,
            "isolation": isolation}
        atomic_json(directory / "result.json", report)
        print(json.dumps({"status": "rejected", "reason": exc.evidence["reason"]}), flush=True)
        return
    admission_seconds = time.monotonic() - admission_started
    model_seconds = float(request["max_seconds"]) - admission_seconds
    if model_seconds <= 0:
        raise TimeoutError("Worker allocation exhausted during execution admission")
    fit_started = time.monotonic()
    with safe_threadpool_limits(limits=threads):
        result = fit_predict(
            data["X_train"], data["y_train"], data.get("X_valid"), data["X_test"],
            y_valid=data.get("y_valid"), task_type=request["task_type"],
            metric=request["metric"], n_classes=request.get("n_classes", 0),
            candidate=request["candidate"], seed=request["seed"], threads=threads,
            max_seconds=model_seconds,
            groups_train=data.get("groups_train"), groups_valid=data.get("groups_valid"),
            task_metadata=request.get("task_metadata"),
        )
    fit_finished = time.monotonic()
    stages = {"preparation": fit_started - started, "fit_predict": fit_finished - fit_started}
    outputs = {"test_pred": result["test_pred"]}
    if result.get("valid_pred") is not None:
        outputs["valid_pred"] = result["valid_pred"]
    if data.get("X_confirmation") is not None:
        # Prediction-only rows: no confirmation labels or metric enter fitting.
        # Supervised bundles also restore target transforms/history offsets and
        # global probability columns; text_linear uses the same bundle contract.
        with safe_threadpool_limits(limits=threads):
            outputs["confirmation_pred"] = predict_bundle(result["model"], data["X_confirmation"])
    confirmation_finished = time.monotonic()
    stages["confirmation_predict"] = confirmation_finished - fit_finished
    if request["task_type"] == "anomaly_detection" and data.get("X_valid") is not None:
        from frankenml_anomaly import perturbation_probe
        try:
            result.setdefault("metadata", {})["perturbation_probe"] = perturbation_probe(
                result["model"], data["X_train"], data["X_valid"], result["valid_pred"], request["seed"])
        except (ValueError, TypeError, ArithmeticError) as exc:
            result.setdefault("metadata", {})["perturbation_probe"] = {
                "available": False, "reason": type(exc).__name__}
    diagnostics_finished = time.monotonic()
    stages["optional_diagnostics"] = diagnostics_finished - confirmation_finished
    from frankenml_metrics import validate_predictions
    for key, frame_key in (("test_pred", "X_test"), ("valid_pred", "X_valid"),
                           ("confirmation_pred", "X_confirmation")):
        if key not in outputs:
            continue
        frame = data.get(frame_key)
        if frame is None:
            raise ValueError(f"{key} has no corresponding input rows")
        outputs[key] = validate_predictions(outputs[key], len(frame), request["task_type"],
                                            request.get("n_classes") or None)
    validated = time.monotonic()
    stages["output_validation"] = validated - diagnostics_finished
    # A successful result marker is written only after every output satisfies
    # the prediction contract; invalid arrays are never published as artifacts.
    np.savez_compressed(directory / "predictions.npz", **outputs)
    if request.get("save_model", True):
        # The parent never unpickles a file produced by arbitrary Python.
        with (directory / "model.pkl").open("wb") as out:
            pickle.dump(result["model"], out, protocol=pickle.HIGHEST_PROTOCOL)
    serialized = time.monotonic()
    stages["artifact_serialization"] = serialized - validated
    report = {k: result.get(k) for k in ("best_iteration", "feature_importance", "fit_seconds", "metadata")}
    report["actual_training_rows"] = len(data["X_train"])
    report["actual_training_target_rows"] = len(data["y_train"]) if data["y_train"] is not None else 0
    report["actual_validation_rows"] = len(data["X_valid"]) if data.get("X_valid") is not None else 0
    report["actual_test_rows"] = len(data["X_test"])
    report["actual_confirmation_rows"] = len(data["X_confirmation"]) if data.get("X_confirmation") is not None else 0
    report["worker_elapsed_seconds"] = time.monotonic() - started
    report["execution_admission"] = admission
    report["admission_seconds"] = admission_seconds
    report["worker_stage_seconds"] = stages
    report["worker_stage_seconds_scope"] = (
        "Measured consecutive wall intervals. fit_predict includes feature processing, "
        "model training and valid/test prediction; it is not pure training CPU time. "
        "Confirmation is prediction-only. Final report writing is excluded.")
    report["toolkit_enabled"] = toolkit_enabled
    report["isolation"] = isolation
    report["thread_control"] = thread_control_diagnostics()
    from frankenml_journal import atomic_json
    atomic_json(directory / "result.json", report)
    print(json.dumps({"status": "ok", "seconds": report["worker_elapsed_seconds"],
                      "best_iteration": report["best_iteration"]}), flush=True)


if __name__ == "__main__":
    try:
        main(Path(sys.argv[1]))
    except Exception:
        traceback.print_exc()
        raise

