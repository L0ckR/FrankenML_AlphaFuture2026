#!/usr/bin/env python3
"""Development-only replay of the frozen method through production fit_predict."""
from __future__ import annotations
import hashlib
import json
import os
from pathlib import Path
import sys
for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[name] = "4"
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import numpy as np
import pandas as pd
from frankenml_models import fit_predict
from frankenml_search import initial_portfolio


def macro(y, p):
    hard = p.argmax(axis=1)
    tp = np.bincount(y[y == hard], minlength=p.shape[1])
    total = np.bincount(y, minlength=p.shape[1]) + np.bincount(hard, minlength=p.shape[1])
    return float(np.mean(2. * tp / np.maximum(total, 1)))


def main():
    output = ROOT / "experiments/local_v9/classification_shift"
    if (output / "runtime_dev_replay.json").exists():
        raise RuntimeError("The frozen production replay has already run")
    source = pd.read_csv(ROOT / "official/multiclass/participants/train.csv")
    y, classes = pd.factorize(source.pop("attack_cat"), sort=True)
    source = source.drop(columns="id")
    target = pd.read_csv(ROOT / "official/multiclass/participants/test.csv").drop(columns="id")
    with np.load(output / "split.npz") as data:
        # Do not load or evaluate the spent audit partitions.
        split = {name: data[name] for name in ("train", "valid", "dev_random", "dev_shift")}
    candidate = next(c for c in initial_portfolio("classification", "macro_f1")
                     if c["features"].get("domain_weighting") == "conditional")
    train, valid = split["train"], split["valid"]
    result = fit_predict(source.iloc[train], y[train], source.iloc[valid], target,
                         y_valid=y[valid], task_type="classification", metric="macro_f1",
                         n_classes=len(classes), candidate=candidate, seed=20261031,
                         threads=4, max_seconds=180.)
    with np.load(output / "baseline_lgb.npz") as data:
        base_lgb = data["prediction"][valid]
    with np.load(output / "baseline_et.npz") as data:
        base_et = data["prediction"][valid]
    baseline = .8 * base_lgb + .2 * base_et
    adapted = .8 * result["valid_pred"] + .2 * base_et
    metrics = {}
    for name in ("valid", "dev_random", "dev_shift"):
        mask = np.isin(valid, split[name])
        before, after = macro(y[valid][mask], baseline[mask]), macro(y[valid][mask], adapted[mask])
        metrics[name] = {"baseline": before, "runtime_conditional": after, "gain": after - before}
    report = {"candidate": candidate, "metadata": result["metadata"], "best_iteration": result["best_iteration"],
              "development_metrics": metrics, "audit_reused": False,
              "research_difference": "Domain reference is training+validation features only; canonical hash-group folds and bounded production deadline replace research full-source group folds.",
              "source_sha256": {name: hashlib.sha256((ROOT / "src" / name).read_bytes()).hexdigest()
                                for name in ("frankenml_domain.py", "frankenml_models.py", "frankenml_search.py")}}
    np.savez_compressed(output / "runtime_dev_replay.npz", valid=result["valid_pred"], test=result["test_pred"])
    (output / "runtime_dev_replay.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
