"""Separate CUDA TabM research worker; frozen agent sources stay untouched.

Uses the existing training-only MixedPreprocessor and TabMConfig, and the
Apache-2.0 TabM core vendored from yandex-research/tabm commit
28e47ae301c92ec37787dde1ce923a0793f405b4. Its license remains in that vendored
.py file. This CUDA training loop is an independent local adapter, not a global
patch of the frozen CPU learner. No downloads, pretrained weights or compilation.
"""
from __future__ import annotations

import hashlib
import math
from dataclasses import asdict
from pathlib import Path
import time

import numpy as np


def require(condition, message):
    if not condition:
        raise ValueError(message)


def check_time(deadline):
    if time.monotonic() >= deadline:
        raise TimeoutError("CUDA TabM wall budget exhausted")


def metric_value(y, p, task_type, metric):
    if task_type == "regression":
        residual = np.asarray(p) - np.asarray(y)
        return float(np.abs(residual).mean() if metric == "mae" else np.sqrt(np.square(residual).mean()))
    hard = p.argmax(1)
    classes = p.shape[1]
    tp = np.bincount(y[y == hard], minlength=classes)
    return float(np.mean(2. * tp / np.maximum(np.bincount(y, minlength=classes) +
                                             np.bincount(hard, minlength=classes), 1)))


def fit_predict(X_fit, y_fit, X_stop, y_stop, X_query, *, recipe, n_classes, seed,
                threads, max_seconds, refit=False, task_metadata=None, task_type=None,
                metric=None):
    """Same worker API for ordinary classification and regression, CUDA only.

    Refit requires params.best_iteration and receives no validation labels.
    The caller enforces a hard process deadline; cooperative checks retain only
    complete evaluated checkpoints. Preprocessing, weights and target scaling
    use fit rows only. Query frames are label-free and never fitted on.
    """
    started = time.monotonic()
    deadline = started + float(max_seconds)
    require(math.isfinite(deadline) and max_seconds > 0, "Invalid neural budget")
    task_metadata = dict(task_metadata or {})
    task_type = task_type or task_metadata.get("task_type") or ("classification" if n_classes > 1 else "regression")
    metric = metric or task_metadata.get("metric") or ("macro_f1" if task_type == "classification" else "rmse")
    require(task_type in {"classification", "regression"}, "Unsupported TabM task")
    require(metric in ({"macro_f1"} if task_type == "classification" else {"rmse", "mae"}), "Unsupported TabM metric")
    require(task_metadata.get("execution_device", "cuda") in {"cuda", "cuda:0"}, "CUDA adapter does not fall back to CPU")
    require(1 <= int(threads) <= 8, "Invalid CPU preprocessing thread limit")
    require(not recipe.get("features"), "CUDA TabM uses its declared train-only preprocessor")
    require(not refit or (X_stop is None and y_stop is None), "Fixed refit must not receive stop data")
    require(refit or (X_stop is not None and y_stop is not None), "Explicit validation required")

    import pandas as pd
    import torch
    import frankenml_tabm as frozen
    import frankenml_tabm_vendor as vendor
    from frankenml_tabm import MixedPreprocessor, TabMConfig, mean_prediction, per_head_loss

    require(torch.cuda.is_available(), "CUDA Torch/device unavailable; no CPU fallback")
    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    memory_fraction = float(task_metadata.get("gpu_memory_fraction", .5))
    require(0.05 <= memory_fraction <= .5, "Neural GPU allocation must not exceed half the device")
    torch.cuda.set_per_process_memory_fraction(memory_fraction, device)
    torch.cuda.reset_peak_memory_stats(device)
    provided = dict(recipe.get("params", {}))
    normalized, ignored = frozen.normalize_tabm_params(provided)
    require(not ignored and normalized == provided, "TabM parameters ignored or clamped")
    fixed_epochs = normalized.pop("best_iteration", None)
    if refit:
        require(fixed_epochs is not None and int(fixed_epochs) > 0, "Fixed refit requires learned epoch count")
        normalized["max_epochs"] = int(fixed_epochs)
    else:
        require(fixed_epochs is None, "Search fit cannot use locked refit epoch parameter")
    config = TabMConfig(**normalized)
    reserve = min(30., max_seconds * .10)
    training_deadline = deadline - reserve
    old_threads = torch.get_num_threads()
    torch.set_num_threads(int(threads))
    history = []
    best_state = None
    best_epoch = 0
    epochs_completed = 0
    optimizer_updates = 0
    stop_reason = "max_epochs"
    try:
        with torch.random.fork_rng(devices=[0]):
            torch.manual_seed(int(seed))
            torch.cuda.manual_seed(int(seed))
            preprocessor = MixedPreprocessor(config, int(seed)).fit(X_fit, training_deadline)
            arrays = preprocessor.transform(X_fit, training_deadline)
            tensors = tuple(torch.from_numpy(a).to(device) if a is not None else None for a in arrays)
            valid_arrays = preprocessor.transform(X_stop, training_deadline) if not refit else (None, None)
            valid_tensors = tuple(torch.from_numpy(a).to(device) if a is not None else None for a in valid_arrays)
            y = np.asarray(y_fit)
            require(y.ndim == 1 and len(y) == len(X_fit) and len(y) > 0, "Misaligned fit target")
            yv = np.asarray(y_stop) if not refit else np.empty(0)
            require(refit or (yv.ndim == 1 and len(yv) == len(X_stop) and len(yv) > 0), "Misaligned stop target")
            target_mean, target_scale = 0., 1.
            if task_type == "regression":
                y, yv = y.astype(float), yv.astype(float)
                require(np.isfinite(y).all() and np.isfinite(yv).all(), "Nonfinite regression target")
                target_mean, target_scale = float(y.mean()), max(float(y.std()), 1e-12)
                target = torch.as_tensor((y-target_mean)/target_scale, dtype=torch.float32, device=device)
                output_width = 1
            else:
                require(n_classes >= 2 and np.isfinite(y.astype(float)).all() and
                        np.equal(y, y.astype(int)).all(), "Invalid global classification axis")
                require(np.isfinite(yv.astype(float)).all() and np.equal(yv, yv.astype(int)).all(),
                        "Invalid classification validation labels")
                y, yv = y.astype(int), yv.astype(int)
                require((y >= 0).all() and (y < n_classes).all() and
                        (yv >= 0).all() and (yv < n_classes).all(), "Target outside declared class axis")
                target = torch.as_tensor(y, dtype=torch.long, device=device)
                output_width = int(n_classes)
            weights = np.ones(len(y), dtype=float)
            duplicate_power = float(recipe.get("duplicate_weight_power", 0.))
            class_power = float(recipe.get("class_weight_power", 0.))
            require(0 <= duplicate_power <= 1 and 0 <= class_power <= 1, "Invalid sample weight exponent")
            if duplicate_power:
                groups = pd.util.hash_pandas_object(X_fit, index=False)
                weights = groups.map(groups.value_counts()).to_numpy(float)**(-duplicate_power)
                if task_type == "classification":
                    counts = np.bincount(y, minlength=n_classes)
                    means = np.bincount(y, weights=weights, minlength=n_classes)/np.maximum(counts, 1)
                    weights /= means[y]
            if task_type == "classification" and class_power:
                counts = np.bincount(y, minlength=n_classes)
                weights *= (len(y)/(n_classes*np.maximum(counts, 1)))[y]**class_power
            weights /= weights.mean()
            sample_weight = torch.as_tensor(weights, dtype=torch.float32, device=device)
            model = vendor.TabM.make(n_num_features=0 if arrays[0] is None else arrays[0].shape[1],
                cat_cardinalities=preprocessor.cardinalities_, d_out=output_width,
                k=config.k, d_block=config.d_block, n_blocks=config.n_blocks,
                dropout=config.dropout, num_embeddings=None).to(device)
            require(all(p.device == device for p in model.parameters()), "Neural parameters are not on CUDA")
            require(target.device == device and sample_weight.device == device and
                    all(t.device == device for t in tensors if t is not None), "Training tensors are not on CUDA")
            optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay)

            def predict_tensor_parts(parts, end):
                model.eval()
                count = len(next(t for t in parts if t is not None))
                result = []
                with torch.no_grad():
                    for start in range(0, count, config.prediction_batch_size):
                        check_time(end)
                        batch = tuple(t[start:start+config.prediction_batch_size] if t is not None else None for t in parts)
                        require(all(t.device == device for t in batch if t is not None), "Prediction tensors left CUDA")
                        result.append(mean_prediction(model(*batch), task_type).detach().cpu().numpy())
                        check_time(end)
                joined = np.concatenate(result) if result else np.empty((0, n_classes) if task_type == "classification" else 0)
                return joined*target_scale+target_mean if task_type == "regression" else joined

            best_value = -math.inf if task_type == "classification" else math.inf
            stale, last_epoch_seconds = 0, 0.
            rng = np.random.default_rng(int(seed))
            for epoch in range(1, config.max_epochs+1):
                if time.monotonic()+last_epoch_seconds >= training_deadline:
                    stop_reason = "deadline"
                    break
                epoch_started = time.monotonic()
                model.train()
                order = rng.permutation(len(y))
                total_loss, seen = 0., 0
                try:
                    for begin in range(0, len(y), config.batch_size):
                        check_time(training_deadline)
                        indices = torch.as_tensor(order[begin:begin+config.batch_size], dtype=torch.long, device=device)
                        batch = tuple(t[indices] if t is not None else None for t in tensors)
                        optimizer.zero_grad(set_to_none=True)
                        loss = per_head_loss(model(*batch), target[indices], task_type, sample_weight[indices],
                                             regression_loss="absolute" if metric == "mae" else "squared")
                        require(bool(torch.isfinite(loss)), "Nonfinite CUDA neural loss")
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(model.parameters(), config.gradient_clip, error_if_nonfinite=True)
                        optimizer.step()
                        optimizer_updates += 1
                        total_loss += float(loss.detach())*len(indices)
                        seen += len(indices)
                    value = None if refit else metric_value(yv, predict_tensor_parts(valid_tensors, training_deadline), task_type, metric)
                    require(value is None or math.isfinite(value), "Nonfinite neural validation metric")
                    torch.cuda.synchronize(device)
                    check_time(training_deadline)
                except TimeoutError:
                    stop_reason = "deadline"
                    break
                epochs_completed = epoch
                last_epoch_seconds = time.monotonic()-epoch_started
                improved = refit or ((value > best_value+config.min_delta) if task_type == "classification"
                                    else (value < best_value-config.min_delta))
                if improved:
                    best_epoch, best_value = epoch, value
                    best_state = {key: value.detach().clone() for key, value in model.state_dict().items()}
                    stale = 0
                else:
                    stale += 1
                history.append({"epoch": epoch, "validation_metric": value,
                                "training_mean_head_loss": total_loss/max(seen, 1),
                                "elapsed_seconds": time.monotonic()-started, "selected": bool(improved)})
                if not refit and stale >= config.patience:
                    stop_reason = "patience"
                    break
            if refit:
                require(epochs_completed == fixed_epochs, "Fixed CUDA TabM refit incomplete; no partial model publication")
                stop_reason = "fixed_epochs_completed"
            require(best_state is not None, "No complete CUDA TabM validation checkpoint")
            model.load_state_dict(best_state)
            valid_prediction = None if refit else predict_tensor_parts(valid_tensors, deadline)
            query_parts = []
            for begin in range(0, len(X_query), config.prediction_batch_size):
                values = preprocessor.transform(X_query.iloc[begin:begin+config.prediction_batch_size], deadline)
                parts = tuple(torch.from_numpy(a).to(device) if a is not None else None for a in values)
                query_parts.append(predict_tensor_parts(parts, deadline))
            query_prediction = np.concatenate(query_parts) if query_parts else np.empty((0, n_classes) if task_type == "classification" else 0)
            require(np.isfinite(query_prediction).all(), "Nonfinite CUDA TabM query prediction")
            if task_type == "classification":
                require(query_prediction.shape == (len(X_query), n_classes), "Global class axis mismatch")
            torch.cuda.synchronize(device)
            check_time(deadline)
            metadata = {"family": "tabm", "model": "TabM", "neural_model_trained": True,
                "adapter_origin": "separate_cuda_adapter_of_frozen_basic_tabm_core", "upstream_commit": "28e47ae301c92ec37787dde1ce923a0793f405b4",
                "execution": {"requested_device": task_metadata.get("execution_device", "cuda"),
                              "effective_device": str(device), "automatic_device_fallback": False,
                              "model_parameter_devices": sorted({str(p.device) for p in model.parameters()}),
                              "training_tensor_devices": sorted({str(t.device) for t in tensors if t is not None}),
                              "target_device": str(target.device), "sample_weight_device": str(sample_weight.device)},
                "torch_version": torch.__version__, "cuda_version": torch.version.cuda,
                "gpu_name": torch.cuda.get_device_name(device), "gpu_memory_fraction": memory_fraction,
                "peak_gpu_allocated_bytes": int(torch.cuda.max_memory_allocated(device)),
                "peak_gpu_reserved_bytes": int(torch.cuda.max_memory_reserved(device)),
                "ignored_params": [], "requested_params": dict(provided),
                "effective_params": {**normalized, **({"best_iteration": fixed_epochs} if refit else {})},
                "config": asdict(config), "refit": bool(refit),
                "task_type": task_type, "metric": metric, "full_refit": bool(refit),
                "best_epoch": best_epoch, "epochs_completed": epochs_completed, "optimizer_updates": optimizer_updates,
                "best_validation_metric": None if refit else best_value,
                "fixed_epochs_requested": fixed_epochs, "stop_reason": stop_reason, "history": history,
                "train_rows": len(X_fit), "stop_rows": 0 if refit else len(X_stop),
                "validation_labels_used": not refit, "target_mean": target_mean, "target_scale": target_scale,
                "preprocessing": preprocessor.summary(), "global_classes": list(range(n_classes)) if task_type == "classification" else None,
                "sample_weight_sha256": hashlib.sha256(weights.astype("<f8").tobytes()).hexdigest(),
                "tabm_preprocessor_source_sha256": hashlib.sha256(Path(frozen.__file__).read_bytes()).hexdigest(),
                "tabm_vendor_source_sha256": hashlib.sha256(Path(vendor.__file__).read_bytes()).hexdigest(),
                "adapter_source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                "wall_seconds": time.monotonic()-started, "no_runtime_downloads": True}
            return {"valid_pred": valid_prediction, "test_pred": query_prediction,
                    "best_iteration": best_epoch, "metadata": metadata}
    finally:
        torch.set_num_threads(old_threads)
