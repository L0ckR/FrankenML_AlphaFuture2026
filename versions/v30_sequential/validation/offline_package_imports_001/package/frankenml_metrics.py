"""Validated metrics and submission serialization for a single-output ML task.

Classification targets in this module are encoded integers.  Original class
labels are used only when serializing the submission or aggregated diagnostics.
"""

from __future__ import annotations

import os
import re
import tempfile
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd
from sklearn import metrics as skm

if TYPE_CHECKING:
    from frankenml_data import TaskData


REGRESSION_METRICS = frozenset({"rmse", "mae", "r2", "rmsle"})
CLASSIFICATION_METRICS = frozenset(
    {"macro_f1", "weighted_f1", "accuracy", "roc_auc", "log_loss", "pr_auc", "f1", "balanced_accuracy"}
)
PROBABILITY_METRICS = frozenset({"roc_auc", "log_loss", "pr_auc"})
CLUSTERING_METRICS = frozenset({"silhouette", "calinski_harabasz", "davies_bouldin", "adjusted_rand", "normalized_mutual_info"})


def normalize_metric(metric: str) -> str:
    """Normalize a metric name, rejecting unsupported or ambiguous names."""
    key = re.sub(r"[\s\-/]+", "_", str(metric).strip().lower()).strip("_")
    aliases = {
        "root_mean_squared_error": "rmse", "root_mean_square_error": "rmse",
        "mean_absolute_error": "mae", "r_squared": "r2", "r^2": "r2", "r²": "r2",
        "root_mean_squared_log_error": "rmsle", "root_mean_squared_logarithmic_error": "rmsle",
        "f1_macro": "macro_f1", "macro_f1_score": "macro_f1", "macrof1": "macro_f1",
        "f1_weighted": "weighted_f1", "weighted_f1_score": "weighted_f1", "weightedf1": "weighted_f1",
        "acc": "accuracy", "balanced_acc": "balanced_accuracy",
        "rocauc": "roc_auc", "auc_roc": "roc_auc", "auroc": "roc_auc",
        "logloss": "log_loss", "cross_entropy": "log_loss", "binary_crossentropy": "log_loss",
        "auc_pr": "pr_auc", "auprc": "pr_auc", "average_precision": "pr_auc",
        "average_precision_score": "pr_auc", "f1_score": "f1", "binary_f1": "f1",
        "silhouette_score": "silhouette", "ari": "adjusted_rand", "adjusted_rand_index": "adjusted_rand",
        "nmi": "normalized_mutual_info", "davies_bouldin_score": "davies_bouldin",
        "calinski_harabasz_score": "calinski_harabasz", "ndcg": "ndcg_at_10",
    }
    key = aliases.get(key, key)
    ranking = re.fullmatch(r"ndcg(?:_*@_*|_*at_*|_+)(\d+)", key)
    if ranking:
        cutoff = int(ranking.group(1))
        if not 1 <= cutoff <= 1000:
            raise ValueError("NDCG cutoff must lie in 1..1000")
        return f"ndcg_at_{cutoff}"
    if key not in REGRESSION_METRICS | CLASSIFICATION_METRICS | CLUSTERING_METRICS:
        raise ValueError(f"Unsupported metric {metric!r}; specify an unambiguous supported metric.")
    return key


def direction(metric: str) -> str:
    return "minimize" if normalize_metric(metric) in {"rmse", "mae", "rmsle", "log_loss", "davies_bouldin"} else "maximize"


def utility(score: float, metric: str) -> float:
    if not np.isfinite(score):
        raise ValueError("A non-finite score cannot be used as an experiment reward.")
    return -float(score) if direction(metric) == "minimize" else float(score)


def validate_predictions(
    pred: Any, n_rows: int, task_type: str, n_classes: int | None = None,
) -> np.ndarray:
    """Return checked predictions; only harmless probability roundoff is fixed.

    Regression accepts N or N x 1. Classification accepts encoded labels (N),
    probabilities (N x K), or binary positive-class probabilities (N or N x 1).
    Binary probabilities are returned as N x 2; encoded labels remain 1-D.
    Invalid probability sums are rejected rather than silently repaired.
    """
    try:
        arr = np.asarray(pred, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError("Predictions must be numeric, using encoded classification labels.") from exc
    if arr.ndim not in (1, 2) or arr.shape[0] != int(n_rows):
        raise ValueError(f"Expected {n_rows} prediction rows, got shape {arr.shape}.")
    if not np.isfinite(arr).all():
        raise ValueError("Predictions contain NaN or infinity.")
    if task_type in {"regression", "ranking", "anomaly_detection", "clustering"}:
        if arr.ndim == 2:
            if arr.shape[1] != 1:
                raise ValueError("This task requires exactly one prediction per row.")
            arr = arr[:, 0]
        if task_type == "clustering":
            if not np.equal(arr, np.floor(arr)).all() or np.any(arr < 0):
                raise ValueError("Cluster identifiers must be nonnegative integers")
            arr = arr.astype(np.int64)
        return arr
    if task_type != "classification":
        raise ValueError(f"Unsupported task type {task_type!r}.")
    if n_classes is None:
        if arr.ndim == 2 and arr.shape[1] > 1:
            n_classes = arr.shape[1]
        elif arr.size and np.equal(arr, np.floor(arr)).all():
            n_classes = max(2, int(arr.max()) + 1)
        else:
            n_classes = 2
    n_classes = int(n_classes)
    if n_classes < 1:
        raise ValueError("Classification requires at least one known class.")
    if arr.ndim == 2 and arr.shape[1] == 1 and n_classes == 2:
        arr = arr[:, 0]
    if arr.ndim == 1:
        if np.equal(arr, np.floor(arr)).all():
            if arr.size and (arr.min() < 0 or arr.max() >= n_classes):
                raise ValueError("Encoded predictions contain an unknown class index.")
            return arr.astype(np.int64)
        if n_classes != 2:
            raise ValueError("Multiclass probabilities must have shape N x n_classes.")
        if (arr < -1e-8).any() or (arr > 1 + 1e-8).any():
            raise ValueError("Binary probabilities must lie in [0, 1].")
        arr = np.clip(arr, 0, 1)
        return np.column_stack((1 - arr, arr))
    if arr.shape[1] != n_classes:
        raise ValueError(f"Expected {n_classes} aligned probability columns, got {arr.shape[1]}.")
    if (arr < -1e-8).any() or (arr > 1 + 1e-8).any():
        raise ValueError("Class probabilities must lie in [0, 1].")
    row_sums = arr.sum(axis=1)
    if not np.allclose(row_sums, 1.0, atol=1e-4, rtol=0):
        raise ValueError("Class probabilities must sum to one in every row.")
    arr = np.clip(arr, 0, 1)
    return arr / arr.sum(axis=1, keepdims=True)


def _classification_inputs(
    y: Any, pred: Any, n_classes: int | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    truth = np.asarray(y)
    if truth.ndim != 1 or not len(truth):
        raise ValueError("Targets must be a non-empty one-dimensional array.")
    try:
        numeric = truth.astype(np.float64)
    except (ValueError, TypeError) as exc:
        raise ValueError("Classification targets must use encoded integer labels.") from exc
    if not np.isfinite(numeric).all() or not np.equal(numeric, np.floor(numeric)).all() or (numeric < 0).any():
        raise ValueError("Classification targets must be finite nonnegative integers.")
    truth = numeric.astype(np.int64)
    raw = np.asarray(pred)
    if n_classes is None:
        n_classes = int(truth.max()) + 1
        if raw.ndim == 2:
            n_classes = max(n_classes, raw.shape[1])
        elif raw.size:
            try:
                p = raw.astype(float)
                if np.isfinite(p).all() and np.equal(p, np.floor(p)).all():
                    n_classes = max(n_classes, int(p.max()) + 1)
                else:
                    n_classes = max(n_classes, 2)
            except (TypeError, ValueError):
                pass
    n_classes = int(n_classes)
    if truth.max() >= n_classes:
        raise ValueError("Targets contain an index outside the global class vocabulary.")
    checked = validate_predictions(pred, len(truth), "classification", n_classes)
    if checked.ndim == 1:
        labels = checked.astype(np.int64)
        probs = np.eye(n_classes, dtype=float)[labels]
    else:
        probs = checked
        labels = probs.argmax(axis=1)
    return truth, labels, probs, n_classes


def score_predictions(y: Any, pred: Any, metric: str, n_classes: int | None = None,
                      *, groups=None, geometry=None) -> float:
    """Compute a metric in its original direction and scale.

    ``pr_auc`` means average precision (macro one-vs-rest for multiclass).
    ``roc_auc`` is macro one-vs-rest for multiclass. ``f1`` is binary F1 with
    encoded class 1 positive; use macro_f1/weighted_f1 for multiclass tasks.
    """
    metric = normalize_metric(metric)
    if metric.startswith("ndcg_at_"):
        truth = np.asarray(y, dtype=float)
        checked = validate_predictions(pred, len(truth), "ranking")
        group = np.asarray(groups) if groups is not None else None
        if (truth.ndim != 1 or not len(truth) or not np.isfinite(truth).all()
                or (truth < 0).any() or (truth > 30).any()):
            raise ValueError("Ranking relevance must be finite and in [0, 30]")
        if group is None or group.ndim != 1 or len(group) != len(truth) or pd.isna(group).any():
            raise ValueError("NDCG requires one nonmissing query group per row")
        gain = np.exp2(truth) - 1
        scores = []
        codes, unique = pd.factorize(group, sort=False)
        ordered = np.argsort(codes, kind="stable")
        boundaries = np.cumsum(np.bincount(codes, minlength=len(unique)))[:-1]
        for ix in np.split(ordered, boundaries):
            scores.append(1. if len(ix) == 1 or not np.any(gain[ix]) else
                          float(skm.ndcg_score(gain[ix][None, :], checked[ix][None, :],
                                              k=int(metric.rsplit('_', 1)[1]), ignore_ties=False)))
        return float(np.mean(scores))
    if metric in CLUSTERING_METRICS:
        labels = validate_predictions(pred, len(pred), "clustering")
        if metric == "adjusted_rand":
            return float(skm.adjusted_rand_score(y, labels))
        if metric == "normalized_mutual_info":
            return float(skm.normalized_mutual_info_score(y, labels))
        if geometry is None or len(geometry) != len(labels):
            raise ValueError("Internal clustering metrics need aligned, train-fitted feature geometry")
        if not 2 <= len(np.unique(labels)) < len(labels):
            raise ValueError("Clustering metric requires 2..n_rows-1 nonempty clusters")
        fn = {"silhouette": skm.silhouette_score, "calinski_harabasz": skm.calinski_harabasz_score,
              "davies_bouldin": skm.davies_bouldin_score}[metric]
        return float(fn(geometry, labels))
    if metric in REGRESSION_METRICS:
        truth = np.asarray(y, dtype=float)
        if truth.ndim != 1 or not len(truth) or not np.isfinite(truth).all():
            raise ValueError("Regression targets must be a non-empty finite vector.")
        checked = validate_predictions(pred, len(truth), "regression")
        if metric == "rmse":
            score = np.sqrt(skm.mean_squared_error(truth, checked))
        elif metric == "mae":
            score = skm.mean_absolute_error(truth, checked)
        elif metric == "r2":
            if len(truth) < 2:
                raise ValueError("R2 requires at least two validation rows.")
            score = skm.r2_score(truth, checked, force_finite=True)
        else:
            if (truth < 0).any() or (checked < 0).any():
                raise ValueError("RMSLE requires nonnegative targets and predictions.")
            score = np.sqrt(skm.mean_squared_log_error(truth, checked))
    else:
        truth, labels, probs, k = _classification_inputs(y, pred, n_classes)
        all_labels = np.arange(k)
        if metric in {"macro_f1", "weighted_f1"}:
            score = skm.f1_score(truth, labels, average=metric.split("_")[0], labels=all_labels, zero_division=0)
        elif metric == "f1":
            if k != 2:
                raise ValueError("Unqualified F1 is binary; specify macro_f1 or weighted_f1 for multiclass.")
            score = skm.f1_score(truth, labels, average="binary", pos_label=1, zero_division=0)
        elif metric == "accuracy":
            score = skm.accuracy_score(truth, labels)
        elif metric == "balanced_accuracy":
            score = skm.balanced_accuracy_score(truth, labels)
        elif metric == "log_loss":
            if k < 2:
                raise ValueError("Log loss requires at least two globally known classes.")
            score = skm.log_loss(truth, probs, labels=all_labels)
        elif metric == "roc_auc":
            if k < 2 or len(np.unique(truth)) != k:
                raise ValueError("ROC AUC is undefined when a validation class is absent.")
            score = skm.roc_auc_score(truth, probs[:, 1]) if k == 2 else skm.roc_auc_score(
                truth, probs, labels=all_labels, multi_class="ovr", average="macro"
            )
        else:
            if k < 2 or len(np.unique(truth)) != k:
                raise ValueError("PR AUC is undefined when a validation class is absent.")
            score = skm.average_precision_score(truth, probs[:, 1]) if k == 2 else skm.average_precision_score(
                np.eye(k, dtype=int)[truth], probs, average="macro"
            )
    if not np.isfinite(score):
        raise ValueError(f"{metric} produced a non-finite validation score.")
    return float(score)


def _scalar(value: Any) -> Any:
    if isinstance(value, np.generic):
        value = value.item()
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        return value if np.isfinite(value) else None
    return str(value)


def metric_summary(
    y: Any, pred: Any, task_type: str, metric: str, classes: list[Any] | None = None,
) -> dict[str, Any]:
    """Return aggregate diagnostics, never row-level target/prediction pairs."""
    metric = normalize_metric(metric)
    summary: dict[str, Any] = {"metric": metric, "direction": direction(metric), "n_rows": int(len(y))}
    if task_type == "classification":
        truth, labels, probs, k = _classification_inputs(y, pred, len(classes) if classes is not None else None)
        summary["score"] = score_predictions(truth, probs, metric, k)
        for name in ("accuracy", "macro_f1", "weighted_f1", "balanced_accuracy"):
            summary[name] = score_predictions(truth, probs, name, k)
        precision, recall, f1, support = skm.precision_recall_fscore_support(
            truth, labels, labels=np.arange(k), zero_division=0,
        )
        predicted_counts = np.bincount(labels, minlength=k)
        summary["per_class"] = [
            {"class_index": i, "class_label": _scalar(classes[i]) if classes is not None else i,
             "support": int(support[i]), "predicted_count": int(predicted_counts[i]),
             "precision": float(precision[i]), "recall": float(recall[i]), "f1": float(f1[i]),
             "error_count": int(np.sum((truth == i) & (labels != i)))}
            for i in range(k)
        ]
        matrix = skm.confusion_matrix(truth, labels, labels=np.arange(k))
        if k <= 40:
            summary["confusion_matrix"] = matrix.tolist()
        confused = [(int(matrix[i, j]), i, j) for i, j in zip(*np.nonzero(matrix)) if i != j]
        summary["largest_confusions"] = [
            {"true_class_index": int(i), "predicted_class_index": int(j), "count": count}
            for count, i, j in sorted(confused, reverse=True)[:20]
        ]
        summary["missing_validation_classes"] = np.flatnonzero(support == 0).tolist()
    elif task_type == "regression":
        truth = np.asarray(y, dtype=float)
        checked = validate_predictions(pred, len(truth), "regression")
        summary["score"] = score_predictions(truth, checked, metric)
        summary["rmse"] = score_predictions(truth, checked, "rmse")
        summary["mae"] = score_predictions(truth, checked, "mae")
        if len(truth) >= 2:
            summary["r2"] = score_predictions(truth, checked, "r2")
        residual = checked - truth
        summary["residual_quantiles"] = {
            str(q): float(np.quantile(residual, q)) for q in (0, .1, .25, .5, .75, .9, 1)
        }
        edges = np.unique(np.quantile(truth, np.linspace(0, 1, 11)))
        bins = np.searchsorted(edges[1:-1], truth, side="right")
        deciles = []
        for b in np.unique(bins):
            mask = bins == b
            err = residual[mask]
            deciles.append({
                "bin": int(b), "count": int(mask.sum()),
                "target_min": float(truth[mask].min()), "target_max": float(truth[mask].max()),
                "mean_target": float(truth[mask].mean()), "mean_prediction": float(checked[mask].mean()),
                "bias": float(err.mean()), "mae": float(np.abs(err).mean()),
                "rmse": float(np.sqrt(np.mean(err ** 2))),
            })
        summary["residual_by_target_decile"] = deciles
    else:
        raise ValueError(f"Unsupported task type {task_type!r}.")
    return summary


def write_submission(task: TaskData, pred: Any, path: Path | str | None = None) -> Path:
    """Atomically serialize the explicit output contract and preserve test order.

    Label tasks decode probabilities to original labels. Probability tasks use
    their declared positive class or map sample columns to original class names.
    Placeholder values in the sample never determine the prediction format.
    """
    n = len(task.test)
    checked = validate_predictions(pred, n, task.task_type, len(task.classes) if task.task_type == "classification" else None)
    schema = list(task.sample_submission.columns)
    if not schema or len(schema) != len(set(schema)):
        raise ValueError("The submission schema is empty or has duplicate columns.")
    if len(task.sample_submission) != n:
        raise ValueError("sample_submission row count differs from test row count.")
    output_ids = [col for col in schema if col in task.id_columns]
    output_targets = [col for col in schema if col not in output_ids]
    output_kind = getattr(task, "output_kind", "") or ("labels" if task.task_type == "classification" else "regression")
    if output_kind != "class_probabilities" and len(output_targets) != 1:
        raise ValueError(f"Expected one output target column, found {output_targets!r}.")
    result = pd.DataFrame(index=np.arange(n))
    if output_ids:
        test_ids = task.test.loc[:, output_ids]
        if test_ids.isna().any().any() or test_ids.duplicated().any():
            raise ValueError("Test identifiers are missing or duplicated.")
        sample_ids = task.sample_submission.loc[:, output_ids]
        if sample_ids.isna().any().any() or sample_ids.duplicated().any():
            raise ValueError("Sample identifiers are missing or duplicated.")
        expected = pd.MultiIndex.from_frame(test_ids.astype(str))
        observed = pd.MultiIndex.from_frame(sample_ids.astype(str))
        if len(expected.difference(observed)) or len(observed.difference(expected)):
            raise ValueError("Sample identifiers do not match test identifiers.")
        for col in output_ids:
            result[col] = task.test[col].to_numpy(copy=True)
    if task.task_type == "classification":
        labels = checked.argmax(axis=1) if checked.ndim == 2 else checked.astype(np.int64)
        probs = checked if checked.ndim == 2 else np.eye(len(task.classes), dtype=float)[labels]
        if output_kind == "labels":
            result[output_targets[0]] = np.asarray(task.classes, dtype=object)[labels]
        elif output_kind == "binary_probability":
            if len(task.classes) != 2:
                raise ValueError("binary_probability requires exactly two original classes.")
            positive_class = getattr(task, "positive_class", None)
            if positive_class is None:
                positive_class = task.classes[-1]
            names = [str(label) for label in task.classes]
            if str(positive_class) not in names:
                raise ValueError("The declared positive class is unknown.")
            result[output_targets[0]] = probs[:, names.index(str(positive_class))]
        elif output_kind == "class_probabilities":
            names = [str(label) for label in task.classes]
            if len(names) != len(set(names)) or set(output_targets) != set(names) or len(output_targets) != len(names):
                raise ValueError("Sample probability columns do not match the original class vocabulary.")
            for column in output_targets:
                result[column] = probs[:, names.index(column)]
        else:
            raise ValueError(f"Unsupported classification output contract {output_kind!r}.")
    elif output_kind in {"regression", "ranking_scores", "anomaly_scores", "cluster_labels"}:
        if output_kind == "cluster_labels":
            maximum = getattr(task, "task_metadata", {}).get("n_clusters")
            if maximum is not None and len(checked) and checked.max() >= maximum:
                raise ValueError("Cluster labels exceed the declared cluster count")
        result[output_targets[0]] = checked
    else:
        raise ValueError(f"Unsupported regression output contract {output_kind!r}.")
    result = result.loc[:, schema]
    if len(result) != n or result.isna().any().any():
        raise ValueError("Submission has missing values or an incorrect row count.")
    destination = Path(path) if path is not None else Path(task.output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", newline="", dir=destination.parent,
            prefix=".submission_", suffix=".csv", delete=False,
        ) as handle:
            temporary = handle.name
            result.to_csv(handle, index=False, float_format="%.17g")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, destination)
        temporary = None
    finally:
        if temporary is not None:
            Path(temporary).unlink(missing_ok=True)
    return destination
