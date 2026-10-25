"""Source-traceable TabNet/CNN-BiLSTM architectures; no files or network in fit.

Architectures follow Ziad Amgad (2025), sections 3.3.3--3.3.4. The original
resampled random test population is deliberately not reproduced on our holdout.
All unknown choices and PyTorch differences are recorded in source_provenance.json.
The bundled upstream TabNet and imbalanced-learn retain their MIT notices.
"""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd
from sklearn.feature_selection import mutual_info_classif
from sklearn.metrics import f1_score
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "vendor"))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def array_sha(value):
    a = np.ascontiguousarray(value)
    return hashlib.sha256(str(a.dtype).encode() + str(a.shape).encode() + a.tobytes()).hexdigest()


def class_counts(y, n_classes):
    return np.bincount(np.asarray(y, dtype=np.int64), minlength=n_classes).tolist()


def verified_vendor():
    manifest = json.loads((HERE / "vendor_manifest.json").read_text())
    for row in manifest["files"]:
        path = HERE / row["relative_path"]
        require(path.is_file() and hashlib.sha256(path.read_bytes()).hexdigest() == row["sha256"],
                "Vendored implementation differs from source manifest")
    return manifest


class FitOnlyFeatures:
    """Learn robust scalar transforms and categorical vocabulary on fit rows only."""
    def fit(self, frame):
        frame = pd.DataFrame(frame)
        require(len(frame) > 1 and frame.shape[1] > 0, "Nonempty fit matrix required")
        require(frame.columns.is_unique, "Duplicate predictor names")
        self.columns = list(frame.columns)
        self.numeric = [c for c in self.columns if pd.api.types.is_numeric_dtype(frame[c])]
        self.categories = {}
        self.states = {}
        for col in self.columns:
            if col not in self.numeric:
                self.categories[col] = {value: i for i, value in enumerate(sorted(set(frame[col].fillna("<missing>").astype(str))))}
                continue
            values = pd.to_numeric(frame[col], errors="coerce").replace([np.inf, -np.inf], np.nan)
            med = float(values.median()) if values.notna().any() else 0.
            values = values.fillna(med).to_numpy(float)
            q1, q3 = np.quantile(values, [.25, .75])
            # Paper IQR replacement; zero-IQR columns retain their finite values.
            lo, hi = (float(q1 - 1.5 * (q3 - q1)), float(q3 + 1.5 * (q3 - q1))) if q3 > q1 else (-np.inf, np.inf)
            bounded = np.where((values < lo) | (values > hi), med, values)
            skew = float(pd.Series(bounded).skew())
            # Signed log is an explicit safe extension of the under-specified negative-skew rule.
            signed_log = bool(np.isfinite(skew) and abs(skew) > 1.)
            self.states[col] = (med, lo, hi, signed_log)
        matrix = self._encode(frame)
        with np.errstate(invalid='ignore', divide='ignore'):
            corr = np.nan_to_num(np.corrcoef(matrix, rowvar=False), nan=0.) if matrix.shape[1] > 1 else np.ones((1, 1))
        keep = []
        for i in range(matrix.shape[1]):
            if not any(abs(corr[i, j]) >= .75 for j in keep):
                keep.append(i)
        self.keep = np.array(keep, dtype=np.int64)
        return self

    def _encode(self, frame):
        require(list(frame.columns) == self.columns, "Predictor schema/order changed")
        out = []
        for col in self.columns:
            if col in self.categories:
                out.append(frame[col].fillna("<missing>").astype(str).map(self.categories[col]).fillna(-1).to_numpy(float))
            else:
                med, lo, hi, signed_log = self.states[col]
                values = pd.to_numeric(frame[col], errors="coerce").replace([np.inf, -np.inf], np.nan).fillna(med).to_numpy(float)
                values = np.where((values < lo) | (values > hi), med, values)
                if signed_log:
                    values = np.sign(values) * np.log1p(np.abs(values))
                out.append(values)
        result = np.column_stack(out).astype(np.float32)
        require(np.isfinite(result).all(), "Feature transform produced nonfinite values")
        return result

    def transform(self, frame):
        return self._encode(pd.DataFrame(frame))[:, self.keep]


def resample_fit(matrix, y, *, n_classes, seed, threads):
    """RUS -> ADASYN -> ENN, with prospectively specified generic support bounds."""
    from imblearn.over_sampling import ADASYN
    from imblearn.under_sampling import EditedNearestNeighbours, RandomUnderSampler
    before = np.bincount(y, minlength=n_classes)
    require(np.all(before >= 2), "ADASYN requires at least two real fit rows in every class")
    # The thesis omits sampling ratios. Use one fixed rule; never tune it on validation.
    target = max(32, min(20000, int(np.quantile(before, .75))))
    under = {i: min(int(c), target) for i, c in enumerate(before)}
    x1, y1 = RandomUnderSampler(sampling_strategy=under, random_state=seed).fit_resample(matrix, y)
    count1 = np.bincount(y1, minlength=n_classes)
    over = {i: target for i, count in enumerate(count1) if count < target}
    if over:
        neighbours = min(5, min(int(count1[i]) - 1 for i in over))
        x2, y2 = ADASYN(sampling_strategy=over, random_state=seed, n_neighbors=neighbours).fit_resample(x1, y1)
    else:
        neighbours = None
        x2, y2 = x1, y1
    x3, y3 = EditedNearestNeighbours(sampling_strategy="all", n_neighbors=3, kind_sel="all", n_jobs=threads).fit_resample(x2, y2)
    require(set(np.unique(y3)) == set(range(n_classes)), "ENN removed a class; pipeline unavailable, no fallback")
    require(np.isfinite(x3).all(), "Resampling produced nonfinite predictors")
    return x3.astype(np.float32), y3.astype(np.int64), {
        "method": "RUS_ADASYN_ENN", "training_only": True,
        "requested_class_support": target, "adasyn_neighbours": neighbours,
        "counts_before": before.tolist(), "counts_after_rus": count1.tolist(),
        "counts_after_adasyn": class_counts(y2, n_classes), "counts_after_enn": class_counts(y3, n_classes),
        "real_fit_rows_sha256": array_sha(matrix), "real_fit_labels_sha256": array_sha(y),
        "generated_fit_rows_sha256": array_sha(x3), "generated_fit_labels_sha256": array_sha(y3),
        "fractional_ordinal_categories_possible": True}


class CorePipeline:
    def fit_transform(self, frame, y, *, n_classes, seed, threads):
        self.features = FitOnlyFeatures().fit(frame)
        x = self.features.transform(frame)
        x, yy, resampling = resample_fit(x, y, n_classes=n_classes, seed=seed, threads=threads)
        # This supervised filter only sees original-fit descendants, never dev/confirmation.
        scores = mutual_info_classif(x, yy, random_state=seed, n_neighbors=3)
        self.selected = np.flatnonzero(scores >= .01)
        require(len(self.selected) > 0, "No feature passed the fixed mutual-information threshold")
        self.scaler = StandardScaler().fit(x[:, self.selected])
        out = self.scaler.transform(x[:, self.selected]).astype(np.float32)
        self.metadata = {"fit_only": True, "input_features": len(self.features.columns),
            "after_correlation": len(self.features.keep), "after_mutual_information": len(self.selected),
            "correlation_threshold": .75, "mutual_information_threshold": .01,
            "selected_indices": self.selected.tolist(), "mi_scores": scores.tolist(),
            "resampling": resampling}
        require(np.isfinite(out).all(), "Scaled training predictors are nonfinite")
        return out, yy

    def transform(self, frame):
        result = self.scaler.transform(self.features.transform(frame)[:, self.selected]).astype(np.float32)
        require(np.isfinite(result).all(), "Scaled query predictors are nonfinite")
        return result


def check_probabilities(pred, n_rows, n_classes):
    pred = np.asarray(pred, dtype=np.float64)
    require(pred.shape == (n_rows, n_classes), "Probability shape mismatch")
    require(np.isfinite(pred).all() and (pred >= 0).all() and (pred <= 1 + 1e-7).all(), "Invalid probability values")
    require(np.allclose(pred.sum(axis=1), 1., atol=1e-5), "Probabilities do not sum to one")
    return pred


def make_cnn(n_features, n_classes):
    import torch
    from torch import nn
    class CNNBiLSTM(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv = nn.Conv1d(1, 64, 3, padding=1)
            self.bn1 = nn.BatchNorm1d(64, eps=1e-3, momentum=.01)
            self.lstm1 = nn.LSTM(64, 64, batch_first=True, bidirectional=True)
            self.bn2 = nn.BatchNorm1d(128, eps=1e-3, momentum=.01)
            self.lstm2 = nn.LSTM(128, 128, batch_first=True, bidirectional=True)
            self.dropout = nn.Dropout(.6)
            self.output = nn.Linear(256, n_classes)

        def forward(self, x):
            # Scalar feature axis, not a temporal record/session axis.
            x = torch.nn.functional.pad(x, (0, max(0, 4 - x.shape[1])))
            x = self.bn1(nn.functional.max_pool1d(torch.relu(self.conv(x[:, None, :])), 2))
            x, _ = self.lstm1(x.transpose(1, 2))
            x = self.bn2(nn.functional.max_pool1d(x.transpose(1, 2), 2))
            _, (hidden, _) = self.lstm2(x.transpose(1, 2))
            return self.output(self.dropout(torch.cat((hidden[-2], hidden[-1]), dim=1)))
    return CNNBiLSTM()


def predict_torch(model, matrix, *, device, n_classes):
    import torch
    model.eval()
    outputs = []
    with torch.no_grad():
        for start in range(0, len(matrix), 1024):
            logits = model(torch.as_tensor(matrix[start:start + 1024], device=device))
            outputs.append(logits.softmax(dim=1).cpu().numpy())
    return check_probabilities(np.concatenate(outputs) if outputs else np.empty((0, n_classes)), len(matrix), n_classes)


def train_cnn(x, y, valid_x, valid_y, *, n_classes, seed, device, deadline, epochs=None, maximum_epochs=100):
    import torch
    torch.manual_seed(seed)
    model = make_cnn(x.shape[1], n_classes).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=.001, eps=1e-7)
    rng = np.random.default_rng(seed)
    full_refit = epochs is not None
    ceiling = int(epochs) if full_refit else int(maximum_epochs)
    require(1 <= ceiling <= 100, "Invalid locked epoch count")
    best_state, best_loss, best_epoch, completed = None, float("inf"), 0, 0
    budget_exhausted = False
    history = []
    for epoch in range(1, ceiling + 1):
        model.train()
        order = rng.permutation(len(y))
        epoch_finished = True
        for start in range(0, len(y), 32):
            if time.monotonic() >= deadline:
                budget_exhausted = True
                epoch_finished = False
                break
            ix = order[start:start + 32]
            if len(ix) == 1:
                # Keep every row; train the final singleton with fixed running BN statistics.
                for layer in model.modules():
                    if isinstance(layer, torch.nn.BatchNorm1d): layer.eval()
            optimizer.zero_grad(set_to_none=True)
            loss = torch.nn.functional.cross_entropy(model(torch.as_tensor(x[ix], device=device)), torch.as_tensor(y[ix], device=device))
            require(bool(torch.isfinite(loss)), "CNN training loss is nonfinite")
            loss.backward(); optimizer.step()
        if not epoch_finished:
            break
        completed = epoch
        if full_refit:
            best_epoch = epoch
        else:
            pred = predict_torch(model, valid_x, device=device, n_classes=n_classes)
            dev_loss = float(-np.log(np.clip(pred[np.arange(len(valid_y)), valid_y], 1e-12, 1)).mean())
            history.append({"epoch": epoch, "valid_logloss": dev_loss,
                "valid_macro_f1": float(f1_score(valid_y, pred.argmax(1), labels=np.arange(n_classes), average="macro", zero_division=0))})
            if dev_loss < best_loss:
                best_loss, best_epoch = dev_loss, epoch
                best_state = {k: value.detach().cpu().clone() for k, value in model.state_dict().items()}
            if epoch - best_epoch >= 10:
                break
    if full_refit:
        require(completed == ceiling and not budget_exhausted, "CNN full refit did not complete locked epochs")
    else:
        require(best_state is not None and best_epoch > 0, "CNN has no complete validation checkpoint")
        model.load_state_dict(best_state)
    return model, {"family": "cnn_bilstm", "device": device, "best_epoch": best_epoch,
        "epochs_completed": completed, "maximum_epochs": ceiling, "budget_exhausted": budget_exhausted,
        "full_refit_completed": full_refit, "history": history,
        "architecture": "Conv1D64k3_relu_pool2_BN_BiLSTM64_pool2_BN_BiLSTM128_dropout0.6_softmax"}


def train_tabnet(x, y, valid_x, valid_y, *, n_classes, seed, device, deadline, epochs=None, maximum_epochs=100):
    import torch
    from pytorch_tabnet.tab_model import TabNetClassifier
    from pytorch_tabnet.callbacks import Callback
    full_refit = epochs is not None
    ceiling = int(epochs) if full_refit else int(maximum_epochs)
    require(1 <= ceiling <= 100, "Invalid locked epoch count")
    class TimeBoundary(Callback):
        def __init__(self):
            self.completed = 0
            self.budget_exhausted = False
        def on_batch_begin(self, batch, logs=None):
            if time.monotonic() >= deadline:
                self.budget_exhausted = True
                raise TimeoutError("TabNet stage deadline")
        def on_epoch_end(self, epoch, logs=None):
            self.completed = epoch + 1
    timer = TimeBoundary()
    batch_size = min(1024, len(y))
    # Retain every observation while avoiding a singleton BatchNorm batch.
    if len(y) % batch_size == 1 and batch_size > 2:
        batch_size -= 1
    require(batch_size > 1 and len(y) % batch_size != 1, "Cannot form non-singleton TabNet batches")
    model = TabNetClassifier(n_d=64, n_a=64, n_steps=5, n_independent=2, n_shared=2,
        gamma=1.5, optimizer_fn=torch.optim.Adam, optimizer_params={"lr": .02},
        scheduler_fn=torch.optim.lr_scheduler.StepLR, scheduler_params={"step_size": 10, "gamma": .9},
        seed=seed, device_name=device, verbose=0)
    kwargs = {} if full_refit else {"eval_set": [(valid_x, valid_y)], "eval_name": ["valid"], "eval_metric": ["logloss"]}
    try:
        model.fit(x, y, max_epochs=ceiling, patience=0 if full_refit else 10,
            batch_size=batch_size, virtual_batch_size=128, num_workers=0, drop_last=False,
            callbacks=[timer], compute_importance=False, **kwargs)
    except TimeoutError:
        if full_refit or timer.completed == 0:
            raise
        # Restore only a checkpoint from a fully evaluated epoch; no partial checkpoint is published.
        model._callback_container.on_train_end()
    require(timer.completed > 0, "TabNet has no completed epoch")
    if full_refit:
        require(timer.completed == ceiling and not timer.budget_exhausted, "TabNet refit incomplete")
        best = ceiling
    else:
        best = int(model.best_epoch) + 1
    return model, {"family": "tabnet", "device": str(model.device), "best_epoch": best,
        "epochs_completed": timer.completed, "maximum_epochs": ceiling,
        "budget_exhausted": timer.budget_exhausted, "full_refit_completed": full_refit,
        "batch_size": batch_size, "virtual_batch_size": 128,
        "history": {k: list(v) for k, v in model.history.history.items()},
        "architecture": "TabNet64_64_steps5_independent2_shared2_gamma1.5"}


def fit_model(frame, y, valid_frame, valid_y, *, family, n_classes, seed, threads,
              seconds, device="cuda", locked_epochs=None, search_epochs=100):
    import torch
    verified_vendor()
    require(family in ("tabnet", "cnn_bilstm"), "Unknown source architecture")
    require(device in ("cuda", "cpu"), "Explicit supported device required")
    require(device != "cuda" or torch.cuda.is_available(), "CUDA requested but unavailable; no CPU fallback")
    torch.set_num_threads(threads)
    start = time.monotonic(); deadline = start + float(seconds)
    y = np.asarray(y, dtype=np.int64)
    require(set(np.unique(y)) == set(range(n_classes)), "Every class must occur in fit labels")
    full_refit = locked_epochs is not None
    require((valid_frame is None and valid_y is None) if full_refit else (valid_frame is not None and valid_y is not None),
            "Refit cannot inspect validation labels; search requires fixed validation")
    pipeline = CorePipeline()
    x, yy = pipeline.fit_transform(frame, y, n_classes=n_classes, seed=seed, threads=threads)
    vx = None if full_refit else pipeline.transform(valid_frame)
    prep_seconds = time.monotonic() - start
    require(time.monotonic() < deadline, "Preprocessing exhausted stage budget")
    trainer = train_tabnet if family == "tabnet" else train_cnn
    model, details = trainer(x, yy, vx, None if full_refit else np.asarray(valid_y, np.int64),
        n_classes=n_classes, seed=seed, device=device, deadline=deadline, epochs=locked_epochs, maximum_epochs=search_epochs)
    details.update(wall_seconds=time.monotonic() - start, preprocessing_seconds=prep_seconds,
        training_seconds=time.monotonic() - start - prep_seconds, pipeline=pipeline.metadata,
        real_fit_rows=len(frame), synthetic_training_rows=len(yy), requested_seconds=seconds,
        original_paper_score_reproduced=False, validation_population_resampled=False)
    return {"pipeline": pipeline, "model": model, "family": family, "n_classes": n_classes,
            "device": device, "metadata": details}


def predict_model(bundle, frame):
    matrix = bundle["pipeline"].transform(frame)
    if bundle["family"] == "tabnet":
        prediction = bundle["model"].predict_proba(matrix)
    else:
        prediction = predict_torch(bundle["model"], matrix, device=bundle["device"], n_classes=bundle["n_classes"])
    return check_probabilities(prediction, len(frame), bundle["n_classes"])


def save_model(bundle, directory):
    import pickle
    import torch
    directory = Path(directory); directory.mkdir(parents=True, exist_ok=False)
    common = {k: v for k, v in bundle.items() if k != "model"}
    with (directory / "pipeline.pkl").open("xb") as stream:
        pickle.dump(common, stream, protocol=5)
    if bundle["family"] == "tabnet":
        bundle["model"].save_model(str(directory / "tabnet"))
    else:
        torch.save(bundle["model"].state_dict(), directory / "cnn.pt")


def load_model(directory):
    import pickle
    import torch
    directory = Path(directory)
    with (directory / "pipeline.pkl").open("rb") as stream:
        bundle = pickle.load(stream)
    if bundle["family"] == "tabnet":
        from pytorch_tabnet.tab_model import TabNetClassifier
        model = TabNetClassifier(device_name=bundle["device"])
        model.load_model(str(directory / "tabnet.zip"))
    else:
        model = make_cnn(len(bundle["pipeline"].selected), bundle["n_classes"]).to(bundle["device"])
        model.load_state_dict(torch.load(directory / "cnn.pt", map_location=bundle["device"], weights_only=True))
    bundle["model"] = model
    return bundle
