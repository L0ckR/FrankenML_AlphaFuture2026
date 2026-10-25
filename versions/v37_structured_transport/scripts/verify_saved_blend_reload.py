#!/usr/bin/env python3
"""No-fit reload proof for real V37 positive and negative blend fixtures."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import pickle
import sys
import time

ROOT = Path(__file__).resolve().parents[3]
OUT = None
sys.path.insert(0, str(ROOT / "versions/v33_adaptive_evidence/scripts"))
import verify_tabm_lifecycle as shared


def main():
    global OUT
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    OUT = parser.parse_args().output.resolve()
    original = json.loads((OUT / "verification.json").read_text())
    package = OUT / "package"
    for name, digest in original["source_sha256"].items():
        assert shared.sha(package / name) == digest
    sys.path.insert(0, str(package))
    os.sched_setaffinity(0, {15})
    os.nice(19)
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[name] = "1"
    network = shared.deny_network_keep_local_asyncio()
    import numpy as np
    import pandas as pd
    from frankenml_data import load_task
    from frankenml_models import predict_bundle
    from frankenml_ensemble import apply_postprocess
    from frankenml_engine import Engine
    started = time.monotonic()
    result = {"status": "FAIL", "candidate_sha256": original["archive_sha256"],
        "helper_sha256": shared.sha(__file__), "source_sha256": original["source_sha256"],
        "original_verification_sha256": shared.sha(OUT / "verification.json"),
        "model_fits": 0, "live_provider_calls": 0, "original_task_data_read": False,
        "network": network, "cases": []}
    try:
        for name in ("whole_blend_positive", "whole_blend_negative"):
            task_path = OUT / name / "task/task.md"
            task = load_task(task_path)
            run = next((task_path.parent / "frankenml_runs").iterdir())
            state = json.loads((run / "submission_state.json").read_text())
            selection = json.loads((run / "selection.json").read_text())
            assert state["source"] == "full_data_refit"
            assert state["trained_prediction"] is True and state["full_refit_complete"] is True
            assert len(selection["members"]) == len(state["members"]) == 1
            member = selection["members"][0]
            refit = run / "refits" / ("refit_" + member["trial_id"])
            evidence_path = refit / "evidence.json"
            evidence = json.loads(evidence_path.read_text())
            assert evidence["purpose"] == "full_refit" and evidence["refit_completion"]["complete"] is True
            assert evidence["actual_training_rows"] == len(task.X) and evidence["actual_validation_rows"] == 0
            assert shared.sha(evidence_path) == state["members"][0]["fit_evidence_sha256"]
            model_path = refit / "model.pkl"
            model = pickle.loads(model_path.read_bytes())
            # EnsembleBundle accepts the engine's exact packed member views,
            # not a raw DataFrame. Reuse production view materialization on a
            # read-only shell, without constructor/output writes or training.
            reader = Engine.__new__(Engine)
            reader.task, reader.feature_cache = task, {}
            reader.split_hash = "unused_full_data_reload"
            reader.train_idx, reader.valid_idx = [], []
            assert not member["candidate"].get("feature_code")
            assert all(not entry["recipe"].get("feature_code") for entry in
                member["candidate"].get("ensemble", {}).get("members", []))
            frames = reader._frames(member["candidate"], full=True)
            assert len(frames) == 2
            prediction_frame = frames[1]
            predicted = predict_bundle(model, prediction_frame)
            roundtrip = pickle.loads(pickle.dumps(model, protocol=pickle.HIGHEST_PROTOCOL))
            np.testing.assert_allclose(predict_bundle(roundtrip, prediction_frame), predicted, rtol=1e-7, atol=1e-7)
            with np.load(refit / "predictions.npz", allow_pickle=False) as stored:
                np.testing.assert_allclose(stored["test_pred"], predicted, rtol=1e-7, atol=1e-7)
            final = apply_postprocess(predicted, selection["postprocess"])
            with np.load(run / "final_test_predictions.npz", allow_pickle=False) as stored:
                np.testing.assert_allclose(stored["test_pred"], final, rtol=1e-7, atol=1e-7)
            csv = pd.read_csv(task.output_path, dtype={"sample_key": str}, keep_default_na=False)
            assert csv.sample_key.tolist() == task.test.sample_key.astype(str).tolist()
            np.testing.assert_allclose(csv.outcome.to_numpy(), final, rtol=1e-7, atol=1e-7)
            assert shared.sha(task.output_path) == state["csv_sha256"]
            assert member["candidate"]["family"] == ("llm_ensemble" if name.endswith("positive") else "linear")
            paths = [evidence_path, model_path, refit / "predictions.npz", run / "final_test_predictions.npz",
                task.output_path, run / "submission_state.json", run / "selection.json"]
            result["cases"].append({"case": name, "status": "PASS", "selected_family": member["candidate"]["family"],
                "trial_id": member["trial_id"], "publication_source": state["source"], "full_refit_complete": True,
                "worker_test_prediction_equal": True, "final_prediction_equal": True, "csv_equal": True,
                "input_views": "production Engine._frames(full=True), no constructor, no fit, no output mutations",
                "serialization_roundtrip_equal": True, "csv_row_order_equal": True,
                "tolerance": {"relative": 1e-7, "absolute": 1e-7},
                "artifacts": [{"path": str(path), "sha256": shared.sha(path)} for path in paths]})
        result["status"] = "PASS"
    finally:
        result["wall_seconds"] = time.monotonic() - started
        shared.write(OUT / "whole_blend_reload.json", result)
    print(json.dumps({"status": result["status"], "cases": len(result["cases"]), "model_fits": 0,
        "report_sha256": shared.sha(OUT / "whole_blend_reload.json")}))


if __name__ == "__main__":
    main()
