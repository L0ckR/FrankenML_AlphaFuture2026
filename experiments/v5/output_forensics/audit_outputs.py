from pathlib import Path
import csv, hashlib, json, sys
import numpy as np
BASE = Path(__file__).resolve().parents[1]
SOURCES = BASE / "research/benchmarks/release_full_public_work"
sys.path.insert(0, str(BASE / "v4"))
from frankenml.ensemble import apply_postprocess
rows = []
for task, target in [("regression", "site_eui"), ("classification", "attack_cat")]:
    work = SOURCES / task / "llm3_full_legacy"
    run = next((work / "frankenml_runs").iterdir())
    selection = json.loads((run / "selection.json").read_text())
    profile = json.loads((run / "profile.json").read_text())
    final = np.load(run / "final_test_predictions.npz", allow_pickle=False)["test_pred"]
    components = []
    blended = np.zeros_like(final, dtype=np.float64)
    for member in selection["members"]:
        refit = run / "refits" / ("refit_" + member["trial_id"])
        prediction = np.load(refit / "predictions.npz", allow_pickle=False)["test_pred"]
        evidence = json.loads((refit / "evidence.json").read_text())
        blended += member["weight"] * prediction
        components.append({"trial_id": member["trial_id"], "weight": member["weight"], "status": evidence["status"], "split_hash": evidence["split_hash"], "shape": list(prediction.shape), "finite": bool(np.isfinite(prediction).all()), "classes_seen": evidence["metadata"]["classes_seen"]})
    blended = apply_postprocess(blended, selection["postprocess"])
    supplied = BASE / "restored" / (task + "_submission_measured_v3.csv")
    with supplied.open(newline="", encoding="utf-8-sig") as handle:
        records = list(csv.DictReader(handle))
        columns = list(records[0])
    ids = [r["id"] for r in records]
    output = {"task": task, "rows": len(records), "headers": columns, "expected_headers": ["id",target], "ids_unique": len(ids) == len(set(ids)), "ids_nonempty": all(bool(x.strip()) for x in ids), "source_csv_byte_equal": supplied.read_bytes() == (work / "submission.csv").read_bytes(), "source_csv_sha256": hashlib.sha256(supplied.read_bytes()).hexdigest(), "component_weights_sum": sum(x["weight"] for x in components), "components": components, "stored_final_shape": list(final.shape), "stored_final_finite": bool(np.isfinite(final).all()), "reconstructed_final_max_abs_difference": float(np.max(np.abs(blended-final))), "postprocess": selection["postprocess"]}
    if task == "regression":
        actual = np.asarray([float(r[target]) for r in records], dtype=float)
        output.update(csv_to_final_max_abs_difference=float(np.max(np.abs(actual-final))), csv_to_reconstructed_max_abs_difference=float(np.max(np.abs(actual-blended))), number_unique_values=int(len(np.unique(actual))), quantiles={str(q):float(np.quantile(actual,q)) for q in [0,.01,.1,.5,.9,.99,1]}, mean=float(actual.mean()), std=float(actual.std()), all_zero=bool(np.all(actual==0)), equals_emergency_prior=bool(np.allclose(actual,profile["target_summary"]["mean"])))
    else:
        classes = [x["class_label"] for x in profile["target_summary"]["class_counts"]]
        expected = np.asarray(classes, dtype=object)[final.argmax(axis=1)]
        decoded_blend = np.asarray(classes, dtype=object)[blended.argmax(axis=1)]
        actual = np.asarray([r[target] for r in records],dtype=object)
        labels, counts = np.unique(actual,return_counts=True)
        output.update(class_order=classes, csv_to_final_mismatches=int(np.count_nonzero(actual!=expected)), csv_to_reconstructed_mismatches=int(np.count_nonzero(actual!=decoded_blend)), predicted_counts=dict(zip(labels.tolist(),counts.tolist())), probability_row_sum_max_error=float(np.max(np.abs(final.sum(axis=1)-1))), minimum_probability=float(final.min()), maximum_probability=float(final.max()), allowed_class_labels=bool(set(actual).issubset(classes)), equals_emergency_prior=bool(np.all(actual=="Normal")))
    rows.append(output)
report = {"scope":"Independent calculation from supplied CSV and retained refit NPZ, without trusting previous gates; official test IDs checked separately when available", "tasks":rows}
output_path = Path(__file__).with_name("csv_prediction_reconstruction.json")
output_path.write_text(json.dumps(report,ensure_ascii=False,indent=2)+"\n")
print(json.dumps(report,ensure_ascii=False,indent=2))
