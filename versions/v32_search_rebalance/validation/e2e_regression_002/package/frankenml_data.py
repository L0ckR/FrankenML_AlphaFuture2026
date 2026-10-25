"""Task discovery, aggregate profiling, and reproducible leakage-aware splits."""

from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import re
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit, StratifiedGroupKFold, train_test_split

from frankenml_metrics import CLASSIFICATION_METRICS, CLUSTERING_METRICS, PROBABILITY_METRICS, REGRESSION_METRICS, normalize_metric
from frankenml_paths import resolve_input as _resolve_input, resolve_inputs, resolve_output_path, profile_input_path


@dataclass
class TaskData:
    task_path: Path
    task_dir: Path
    description: str
    train: pd.DataFrame
    test: pd.DataFrame
    dictionary: pd.DataFrame
    sample_submission: pd.DataFrame
    target: str | None
    id_columns: list[str]
    task_type: str
    metric: str
    classes: list[Any]
    X: pd.DataFrame
    y: np.ndarray | None
    X_test: pd.DataFrame
    output_path: Path
    profile: dict[str, Any]
    output_kind: str = ""
    positive_class: Any = None
    groups: np.ndarray | None = None
    test_groups: np.ndarray | None = None
    task_metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def n_classes(self) -> int:
        return len(self.classes)


_CATEGORY_TYPES = {"category", "categorical", "string", "str", "object", "nominal", "категория", "категориальный"}
_ID_ROLES = {"id", "identifier", "row_id", "sample_id", "key", "идентификатор"}
_TARGET_ROLES = {"target", "label", "response", "outcome", "цель", "таргет", "целевая"}
_TEXT_TYPES = {"text", "free_text", "freeform_text", "текст"}
_GROUP_ROLES = {"query", "query_id", "query_group", "group", "group_id", "группа", "запрос"}


def _safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _safe(val) for key, val in value.items()}
    if isinstance(value, (list, tuple, np.ndarray)):
        return [_safe(val) for val in value]
    if isinstance(value, np.generic):
        value = value.item()
    if value is None or value is pd.NA or value is pd.NaT:
        return None
    if isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, (pd.Timestamp, pd.Timedelta)):
        return str(value)
    return str(value)


def _header(path: Path) -> list[str]:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        names = next(csv.reader(handle), [])
    if not names or any(not name for name in names) or len(names) != len(set(names)):
        raise ValueError(f"Empty or duplicate column names in {path.name}.")
    return names


def _metadata(dictionary: pd.DataFrame) -> dict[str, dict[str, str]]:
    keys = {str(col).lower().strip(): col for col in dictionary.columns}
    feature_key = next((keys[name] for name in ("feature", "column", "column_name", "name", "поле") if name in keys), None)
    if feature_key is None:
        raise ValueError("data_dictionary.csv has no feature/column name field.")
    result: dict[str, dict[str, str]] = {}
    for row in dictionary.to_dict("records"):
        feature = str(row[feature_key]).strip()
        if not feature:
            continue
        if feature in result:
            raise ValueError(f"Duplicate dictionary entries for {feature!r}.")
        result[feature] = {str(key).lower().strip(): "" if pd.isna(val) else str(val) for key, val in row.items()}
    return result


def _role(meta: dict[str, str]) -> str:
    return meta.get("role", "").strip().lower()


def _dtype(meta: dict[str, str]) -> str:
    return meta.get("dtype", meta.get("type", "")).strip().lower()


_METRIC_PATTERNS = [
    ("ndcg", r"\bndcg(?:[\s_]*(?:@|at)[\s_]*\d+)?\b"),
    ("silhouette", r"\bsilhouette(?:[ _]score)?\b|силуэт\w*"),
    ("calinski_harabasz", r"\bcalinski[ _-]harabasz\b"),
    ("davies_bouldin", r"\bdavies[ _-]bouldin\b"),
    ("adjusted_rand", r"\badjusted[ _-]rand(?:[ _]index)?\b|\bari\b"),
    ("normalized_mutual_info", r"\bnormalized[ _]mutual[ _]info(?:rmation)?\b|\bnmi\b"),
    ("rmsle", r"\brmsle\b|root\s+mean\s+squared?\s+log(?:arithmic)?\s+error"),
    ("rmse", r"\brmse\b|root\s+mean\s+squared?\s+error"),
    ("mae", r"\bmae\b|mean\s+absolute\s+error"),
    ("r2", r"\br[\s_^]*2\b|\br²|r[ _-]squared"),
    ("macro_f1", r"\bmacro[\s_-]*f[\s_-]*1\b|\bf[\s_-]*1[\s_-]*macro\b|макро[\s_-]*f[\s_-]*1"),
    ("weighted_f1", r"\bweighted[\s_-]*f[\s_-]*1\b|\bf[\s_-]*1[\s_-]*weighted\b|взвешенн\w*[\s_-]*f[\s_-]*1"),
    ("balanced_accuracy", r"\bbalanced[\s_-]+accuracy\b|сбалансированн\w*\s+точност\w*"),
    ("accuracy", r"\baccuracy\b"),
    ("roc_auc", r"\broc[\s_-]*auc\b|\bauc[\s_-]*roc\b|\bauroc\b"),
    ("pr_auc", r"\bpr[\s_-]*auc\b|\bauc[\s_-]*pr\b|\bauprc\b|\baverage[\s_-]+precision\b"),
    ("log_loss", r"\blog[\s_-]*loss\b|\bcross[\s_-]*entropy\b"),
    ("f1", r"\bf[\s_-]*1(?:[\s_-]+score)?\b"),
]


def _infer_metric(description: str) -> str:
    override = os.environ.get("FRANKEN_METRIC", "").strip()
    if override:
        return normalize_metric(override)
    text = description.lower().replace("ё", "е")
    # An explicitly declared unsupported primary metric must not be replaced by
    # a supported diagnostic mentioned later in the document. Restrict this
    # check to clear declarations, so explanatory prose remains usable.
    declaration = re.compile(
        r"(?:(?:primary|main|official)(?:\s+evaluation)?\s+metric|"
        r"(?:основн\w*|главн\w*)\s+метрик\w*)"
        r"\s*[*`]*\s*(?::|=|—|-)\s*[*`]*\s*"
    )
    for match in declaration.finditer(text):
        value = re.split(
            r"[.;!?\n]|\b(?:secondary|auxiliary|additional)\b|дополнительн\w*",
            text[match.end():], maxsplit=1,
        )[0].strip(" *`\r")
        if value and not any(re.search(pattern, value) for _, pattern in _METRIC_PATTERNS):
            raise ValueError(
                f"Unsupported declared primary metric {value!r}; set FRANKEN_METRIC explicitly."
            )
    candidates: list[tuple[float, str]] = []
    occupied: list[tuple[int, int]] = []
    primary = re.compile(r"основн\w*|главн\w*|primary|main\s+metric|official\s+metric")
    for name, pattern in _METRIC_PATTERNS:
        for match in re.finditer(pattern, text, flags=re.IGNORECASE):
            start, end = match.span()
            if any(a <= start and end <= b for a, b in occupied):
                continue
            occupied.append((start, end))
            prefix = text[max(0, start - 30):start].replace("*", "").strip()
            if re.search(r"(?:\bне|\bnot)\s*$", prefix):
                continue
            paragraph_boundary = text.rfind("\n\n", 0, start)
            para_start = paragraph_boundary + 2 if paragraph_boundary >= 0 else 0
            para_end = text.find("\n\n", end)
            if para_end < 0:
                para_end = len(text)
            local = text[para_start:para_end]
            relative = start - para_start
            anchors = list(primary.finditer(local))
            score = 1.0
            if anchors:
                distance = min(abs(relative - anchor.start()) for anchor in anchors)
                if distance <= 180:
                    score = 1000.0 - distance
            if score == 1 and re.search(r"метрик\w*|metric|scor(?:e|ing)", local):
                score = 20.0
            if re.search(r"дополнительн\w*|справочн\w*|secondary|additional|auxiliary", local) and not anchors:
                score -= 30.0
            candidates.append((score, normalize_metric(match.group(0)) if name == "ndcg" else name))
    if not candidates:
        raise ValueError("No supported evaluation metric found in task.md; set FRANKEN_METRIC explicitly.")
    best_score = max(score for score, _ in candidates)
    winners = {name for score, name in candidates if score == best_score}
    if len(winners) != 1:
        raise ValueError(f"The primary metric is ambiguous ({sorted(winners)}); set FRANKEN_METRIC.")
    return winners.pop()


def _infer_target(train_columns: list[str], test_columns: list[str], metadata: dict[str, dict[str, str]]) -> str:
    override = os.environ.get("FRANKEN_TARGET", "").strip()
    if override:
        if override not in train_columns:
            raise ValueError(f"FRANKEN_TARGET={override!r} is not a training column.")
        return override
    declared = [name for name, meta in metadata.items() if _role(meta) in _TARGET_ROLES and name in train_columns]
    if len(declared) == 1:
        return declared[0]
    if len(declared) > 1:
        raise ValueError("Multiple declared targets are unsupported; FRANKEN_TARGET must select one.")
    missing = [col for col in train_columns if col not in test_columns]
    if len(missing) == 1:
        return missing[0]
    raise ValueError(f"Cannot infer a unique target from dictionary or train/test difference: {missing!r}.")


def _check_ids(frame: pd.DataFrame, columns: list[str], label: str, unique: bool = True) -> None:
    if not columns:
        return
    values = frame.loc[:, columns]
    if values.isna().any().any() or values.astype(str).apply(lambda col: col.str.strip().eq("")).any().any():
        raise ValueError(f"{label} has missing identifiers.")
    if unique and values.duplicated().any():
        raise ValueError(f"{label} has duplicate identifiers.")


def _output_contract(
    task_type: str, metric: str, classes: list[Any], sample: pd.DataFrame,
    id_columns: list[str], target: str, description: str, metadata: dict[str, dict[str, str]],
) -> tuple[str, Any, str]:
    outputs = [col for col in sample.columns if col not in id_columns]
    if task_type in {"regression", "ranking", "clustering", "anomaly_detection"}:
        if len(outputs) != 1:
            raise ValueError("This task requires exactly one output column.")
        kind = {"regression": "regression", "ranking": "ranking_scores", "clustering": "cluster_labels",
                "anomaly_detection": "anomaly_scores"}[task_type]
        return kind, None, "not_applicable"
    class_names = [str(label) for label in classes]
    if len(class_names) != len(set(class_names)):
        raise ValueError("Class labels have ambiguous string representations.")
    positive, source = classes[-1], "default_last_sorted_class"
    target_meta = metadata.get(target, {})
    explicit = target_meta.get("positive_class", target_meta.get("positive_label", "")).strip()
    if not explicit:
        pattern = r"(?:positive[ _-]*(?:class|label)|положительн\w*\s+(?:класс\w*|метк\w*))\s*(?:is\b|это\b|:|=|—|-)\s*[`\"']?([\w.<>=+-]+)"
        match = re.search(pattern, description, re.IGNORECASE)
        if match:
            explicit = match.group(1)
            source = "task_prose"
    else:
        source = "dictionary"
    if explicit:
        if explicit not in class_names:
            # Prose may end the declaration with sentence punctuation. Preserve
            # exact dotted labels and keep dictionary declarations strict.
            if source == "task_prose" and explicit.endswith(".") and explicit[:-1] in class_names:
                explicit = explicit[:-1]
            else:
                raise ValueError(f"Declared positive class {explicit!r} is absent from the training class vocabulary.")
        positive = classes[class_names.index(explicit)]
    if len(classes) >= 2 and len(outputs) == len(classes) and set(outputs) == set(class_names):
        return "class_probabilities", positive, source
    if len(outputs) != 1:
        raise ValueError("Probability output columns do not map unambiguously to the original class labels.")
    if metric in PROBABILITY_METRICS:
        text = description.lower()
        probability_words = list(re.finditer(r"probabilit\w*|вероятност\w*", text))
        explicit_probability = any(
            not re.search(r"(?:\bне|\bnot)\s*(?:the\s+)?$", text[max(0, m.start() - 15):m.start()].strip())
            for m in probability_words
        )
        if explicit_probability:
            if len(classes) != 2:
                raise ValueError("Multiclass probability output needs one sample column per original class.")
            return "binary_probability", positive, source
        if not re.search(r"(?:одн\w*\s+)?метк\w*\s+класс\w*|class\s+labels?", text):
            raise ValueError("A probability metric has an ambiguous output contract; task prose or class columns must specify it.")
    return "labels", positive, source


def _task_kind(description: str, metric: str) -> str:
    """Validate explicit task declarations before the legacy prose fallback."""
    aliases = {
        "classification": "classification", "binary classification": "classification",
        "multiclass classification": "classification", "multi class classification": "classification",
        "классификация": "classification", "бинарная классификация": "classification",
        "многоклассовая классификация": "classification",
        "regression": "regression", "регрессия": "regression",
        "clustering": "clustering", "кластеризация": "clustering",
        "ranking": "ranking", "learning to rank": "ranking", "ранжирование": "ranking",
        "anomaly detection": "anomaly_detection", "outlier detection": "anomaly_detection",
        "обнаружение аномалий": "anomaly_detection", "поиск аномалий": "anomaly_detection",
    }
    # A declaration starts a line or sentence; arbitrary mentions remain prose.
    # Strip common Markdown emphasis, preserving underscores within field names.
    declared_text = description.replace("**", "").replace("__", "").replace("`", "")
    declared_text = re.sub(r"(?<!\w)([*_])(?=\S)([^\r\n]*?\S)\1(?!\w)", r"\2", declared_text)
    declarations = re.finditer(
        r"(?:^|(?<=[.;])\s+)[ \t]*(?:[#>+*-][ \t]*)*"
        r"(?:task[ _]+type|тип\s+задачи)\s*[:=]\s*((?:\([^()\r\n]*\)|[^.;\r\n])*)",
        declared_text, re.I | re.M,
    )
    kinds = set()
    for declaration in declarations:
        value = re.sub(r"[_-]+", " ", declaration.group(1)).strip().lower()
        value = re.sub(r"\s+", " ", value).strip("\"'")
        # A bounded annotation may follow an exact alias; it must not declare
        # a different supported task kind or supervision mode.
        value, separator, comment = value.partition("#")
        annotations = [comment] if separator else []
        parenthetical = re.fullmatch(r"(.*?)\s*\(([^()]*)\)\s*", value)
        if parenthetical:
            value = parenthetical.group(1)
            annotations.append(parenthetical.group(2))
        value = value.strip()
        qualifier = re.match(r"^(supervised|unsupervised)\s+", value)
        kind = aliases.get(value[qualifier.end():] if qualifier else value)
        if kind is None or (qualifier and
                ((qualifier.group(1) == "unsupervised") != (kind in {"clustering", "anomaly_detection"}))):
            raise ValueError(f"Unsupported explicit task type {declaration.group(1)!r}")
        annotation = " ".join(annotations)
        annotated_kinds = {route for alias, route in aliases.items()
                           if re.search(r"(?<!\w)" + re.escape(alias) + r"(?!\w)", annotation)}
        incompatible_mode = ((re.search(r"\bunsupervised\b", annotation) and kind not in {"clustering", "anomaly_detection"}) or
                             (re.search(r"\bsupervised\b", annotation) and kind in {"clustering", "anomaly_detection"}))
        if annotated_kinds - {kind} or incompatible_mode:
            raise ValueError("Conflicting explicit task type annotation")
        kinds.add(kind)
    if len(kinds) > 1:
        raise ValueError("Conflicting explicit task type declarations")
    if kinds:
        kind = next(iter(kinds))
        compatible = {
            "classification": metric in CLASSIFICATION_METRICS,
            "regression": metric in REGRESSION_METRICS,
            "clustering": metric in CLUSTERING_METRICS,
            "ranking": metric.startswith("ndcg_at_"),
            "anomaly_detection": metric in {"roc_auc", "pr_auc"},
        }
        if not compatible[kind]:
            raise ValueError(f"Explicit task type {kind!r} conflicts with primary metric {metric!r}")
        return kind

    text = description.lower()
    if metric.startswith("ndcg_at_"):
        return "ranking"
    if metric in CLUSTERING_METRICS or re.search(r"task\s*type\s*:\s*(?:unsupervised\s+)?clustering|задач\w*\s+кластеризац", text):
        if metric not in CLUSTERING_METRICS:
            raise ValueError("Clustering needs an explicit clustering evaluation metric")
        return "clustering"
    if re.search(r"(?:unsupervised\s+)?anomaly\s+detection|outlier\s+detection|(?:поиск|обнаружение)\s+аномали", text):
        if metric not in {"roc_auc", "pr_auc"}:
            raise ValueError("Anomaly score output currently supports ROC AUC or average precision evaluation")
        return "anomaly_detection"
    return "classification" if metric in CLASSIFICATION_METRICS else "regression"


def _special_metadata(description, metadata, task_type):
    result = {}
    if task_type in {"regression", "classification"}:
        declared = [c for c, m in metadata.items() if _role(m) in _GROUP_ROLES]
        if len(declared) > 1:
            raise ValueError("Supervised validation supports exactly one declared group column; combine group constraints first")
        if declared:
            result["group_column"] = declared[0]
    if task_type == "ranking":
        declared = [c for c, m in metadata.items() if _role(m) in _GROUP_ROLES]
        if len(declared) != 1:
            raise ValueError("Ranking requires exactly one dictionary query/group column")
        result["group_column"] = declared[0]
        if re.search(r"linear\s+gain|gain\s*[:=]\s*(?:linear|relevance)\b|линейн\w*\s+(?:gain|выигрыш)", description, re.I):
            raise ValueError("Ranking currently supports exponential gain 2**relevance-1, not linear gain")
        result["metric_contract"] = {"gain": "2**relevance - 1", "discount": "log2(rank+1)",
                                     "zero_ideal_dcg": 1.0, "score_ties": "average"}
    if task_type == "clustering":
        patterns = (r"(?:n_clusters|number\s+of\s+clusters|число\s+кластеров)\s*[:=]\s*(\d+)",
                    r"(?:exactly|ровно|fit)\s+(\d+)\s+(?:clusters|кластер)")
        counts = {int(m.group(1)) for p in patterns for m in re.finditer(p, description, re.I)}
        if len(counts) > 1 or any(k < 2 or k > 256 for k in counts):
            raise ValueError("Ambiguous or out-of-range cluster count (expected 2..256)")
        result["n_clusters"] = next(iter(counts), None)
        result["evaluation_transform"] = ("log1p_standardize_train" if "log1p" in description.lower()
                                           else "standardize_train")
        result["evaluation_geometry_source"] = "declared_log1p" if "log1p" in description.lower() else "default_train_standardized"
    if task_type == "anomaly_detection":
        result.update(selection_kind="label_free_fixed_recipe", score_orientation="higher_is_more_anomalous")
    return result


def load_task(task_path: Path) -> TaskData:
    task_path = Path(task_path).resolve()
    if task_path.is_dir():
        task_path = _resolve_input(task_path, "", "task.md")
    if not task_path.is_file():
        raise FileNotFoundError(task_path)
    task_dir = task_path.parent
    description = task_path.read_text(encoding="utf-8-sig")
    paths = resolve_inputs(task_dir, description)
    output_path = resolve_output_path(task_path, description, paths)
    headers = {name: _header(path) for name, path in paths.items()}
    dictionary = pd.read_csv(paths["data_dictionary.csv"], encoding="utf-8-sig", dtype=str, keep_default_na=False)
    metadata = _metadata(dictionary)
    metric = _infer_metric(description)
    task_type = _task_kind(description, metric)
    unlabeled = task_type in {"clustering", "anomaly_detection"}
    target = None if unlabeled else _infer_target(headers["train.csv"], headers["test.csv"], metadata)
    task_metadata = _special_metadata(description, metadata, task_type)
    group_column = task_metadata.get("group_column")
    if task_type == "regression" and _dtype(metadata.get(target, {})) in _CATEGORY_TYPES:
        raise ValueError("A categorical target conflicts with the declared regression metric.")
    declared_ids = [name for name, meta in metadata.items() if _role(meta) in _ID_ROLES and name in headers["test.csv"]]
    schema_ids = [col for col in headers["sample_submission.csv"] if col in headers["test.csv"] and col != target]
    conventional_ids = [col for col in headers["test.csv"] if re.fullmatch(r"(?:id|row_?id|record_?id|sample_?id|index)", col, re.I)
                        and _role(metadata.get(col, {})) != "feature"]
    provisional_ids = list(dict.fromkeys(declared_ids + schema_ids + conventional_ids))
    lexical_ids = list(dict.fromkeys(provisional_ids + ([group_column] if group_column else [])))
    dtypes = {name: object for name, meta in metadata.items() if _dtype(meta) in _CATEGORY_TYPES | _TEXT_TYPES and name not in lexical_ids}
    # Converters preserve lexical identifiers such as 001 and NA, including their order.
    train = pd.read_csv(paths["train.csv"], encoding="utf-8-sig", low_memory=False,
                        dtype={key: val for key, val in dtypes.items() if key in headers["train.csv"]},
                        converters={key: str for key in lexical_ids if key in headers["train.csv"]})
    test = pd.read_csv(paths["test.csv"], encoding="utf-8-sig", low_memory=False,
                       dtype={key: val for key, val in dtypes.items() if key in headers["test.csv"]},
                       converters={key: str for key in lexical_ids if key in headers["test.csv"]})
    sample = pd.read_csv(paths["sample_submission.csv"], encoding="utf-8-sig", low_memory=False,
                         converters={key: str for key in provisional_ids if key in headers["sample_submission.csv"]})
    if train.empty or test.empty:
        raise ValueError("Training and test data must both contain rows.")
    if len(sample) != len(test):
        raise ValueError("sample_submission and test have different row counts.")
    raw_target = None if unlabeled else train[target]
    if raw_target is not None and raw_target.isna().any():
        raise ValueError("Training targets contain missing values.")
    if unlabeled:
        y, classes = None, []
    elif task_type == "classification":
        encoded, vocabulary = pd.factorize(raw_target, sort=True)
        classes = [_safe(label) for label in vocabulary.tolist()]
        if any(label is None for label in classes) or not classes:
            raise ValueError("Invalid classification vocabulary.")
        y = encoded.astype(np.int64)
    else:
        try:
            y = pd.to_numeric(raw_target, errors="raise").to_numpy(dtype=np.float64)
        except (TypeError, ValueError) as exc:
            raise ValueError("The regression target is not numeric.") from exc
        if not np.isfinite(y).all():
            raise ValueError("Training targets contain infinity or NaN.")
        if metric == "rmsle" and (y < 0).any():
            raise ValueError("Negative target values are incompatible with RMSLE.")
        if task_type == "ranking" and ((y < 0).any() or (y > 30).any() or not np.equal(y, np.floor(y)).all()):
            raise ValueError("Ranking relevance must be integer gains in 0..30")
        classes = []
    class_columns = set(map(str, classes)) if task_type == "classification" else set()
    id_columns = list(dict.fromkeys(declared_ids + [name for name in schema_ids if name not in class_columns] + conventional_ids))
    ignored_labels = [name for name, meta in metadata.items() if _role(meta) in _TARGET_ROLES] if unlabeled else []
    features = [col for col in train.columns if col != target and col != group_column and col not in id_columns and col not in ignored_labels]
    absent = [col for col in features if col not in test.columns]
    if absent:
        raise ValueError(f"Training features missing from test: {absent!r}.")
    if not features:
        raise ValueError("No predictor columns remain after removing identifiers and target.")
    X = train.loc[:, features].copy()
    X_test = test.loc[:, features].copy()
    for col in features:
        if _dtype(metadata.get(col, {})) in _CATEGORY_TYPES:
            # Preserve the dictionary's nominal semantics even for codes such
            # as "001". FeatureBuilder otherwise infers object numeric strings
            # as numbers. Keep each frame's values here: the builder learns its
            # own train-only vocabulary and handles unseen test categories.
            X[col] = X[col].astype("category")
            X_test[col] = X_test[col].astype("category")
    from frankenml_text import detect_text_columns
    explicit_text = [c for c in features if _dtype(metadata.get(c, {})) in _TEXT_TYPES]
    text_columns = detect_text_columns(X, explicit=explicit_text or None)
    X.attrs["text_columns"] = X_test.attrs["text_columns"] = text_columns
    task_metadata["text_columns"] = text_columns
    groups, test_groups = None, None
    if group_column:
        if group_column not in train or group_column not in test:
            raise ValueError("Declared query/group column must exist in train and test")
        if any(frame[group_column].isna().any() or frame[group_column].astype(str).str.strip().eq("").any()
               for frame in (train, test)):
            raise ValueError("Declared query/group values cannot be missing")
        groups, test_groups = train[group_column].astype(str).to_numpy(), test[group_column].astype(str).to_numpy()
    output_ids = [col for col in sample.columns if col in id_columns]
    _check_ids(test, output_ids, "Test")
    _check_ids(sample, output_ids, "Sample submission")
    if output_ids:
        actual = pd.MultiIndex.from_frame(test[output_ids].astype(str))
        template = pd.MultiIndex.from_frame(sample[output_ids].astype(str))
        if len(actual.difference(template)) or len(template.difference(actual)):
            raise ValueError("sample_submission identifiers do not match the test identifiers.")
    output_kind, positive_class, positive_source = _output_contract(
        task_type, metric, classes, sample, id_columns, target, description, metadata,
    )
    # All binary metrics use index 1 as positive. Keep an explicit alternative
    # positive label consistent across model fitting, scoring and serialization.
    if task_type == "classification" and len(classes) == 2 and positive_class == classes[0]:
        classes = [classes[1], classes[0]]
        y = 1 - y
    task = TaskData(task_path, task_dir, description, train, test, dictionary, sample, target,
                    id_columns, task_type, metric, classes, X, y, X_test,
                    output_path, {}, output_kind, positive_class, groups, test_groups, task_metadata)
    task.profile = _build_profile(task, metadata)
    task.profile["positive_class_source"] = positive_source
    task.profile["input_files"] = {name: profile_input_path(path, task_dir) for name, path in paths.items()}
    json.dumps(task.profile, ensure_ascii=False, allow_nan=False)
    return task


def _row_hashes(frame: pd.DataFrame) -> np.ndarray:
    return pd.util.hash_pandas_object(frame, index=False, categorize=True).to_numpy(dtype=np.uint64)


def _forecast_requested(description: str) -> bool:
    text = re.sub(r"[^.!?\n]*(?:не\s+прогноз|not\s+(?:a\s+)?forecast)[^.!?\n]*", "", description.lower())
    return bool(re.search(r"forecast\w*|прогноз\w*|future\s+(?:period|time|date)|будущ\w*\s+(?:период|дат|год)", text))


def _temporal_semantics(column: str, meta: dict[str, str]) -> tuple[int, str]:
    name = re.sub(r"[_\-]+", " ", column.lower())
    description = " ".join(meta.get(key, "") for key in ("description", "description_ru", "unit")).lower()
    role = _role(meta)
    excluded = r"\bbuilt\b|\bbirth\b|\bmanufactur\w*|\bexpiry\b|\bage\b|постройк|рождени|возраст|срок\s+службы"
    if re.search(excluded, name + " " + description):
        return 0, "static_attribute_time"
    if role in {"time", "date", "datetime", "timestamp", "temporal", "period", "дата", "время", "период"}:
        return 5, "dictionary_temporal_role"
    strong = r"код\s+года|год\w*\s+наблюдени|период\w*\s+наблюдени|дата\s+(?:наблюдени|событи|измерени)|(?:observation|event|measurement)\s+(?:date|time|year)|time\s+index"
    if re.search(strong, description + " " + name):
        return 4, "dictionary_observation_time"
    if re.search(r"\b(?:year|date|datetime|timestamp|period|week|month|time)\b|\b(?:год|дата|период)\b", name):
        return 2, "temporal_column_name"
    if re.search(r"(?:календарн\w*\s+год|дата\s+записи|временн\w*\s+метк|calendar\s+year|recording\s+date)", description):
        return 3, "dictionary_time_description"
    return 0, "no_temporal_semantics"


def _time_values(series: pd.Series) -> tuple[np.ndarray | None, str]:
    if pd.api.types.is_numeric_dtype(series.dtype):
        return pd.to_numeric(series, errors="coerce").to_numpy(dtype=float), "numeric_period"
    if pd.api.types.is_datetime64_any_dtype(series.dtype):
        parsed = pd.to_datetime(series, errors="coerce", utc=True)
    else:
        numeric = pd.to_numeric(series, errors="coerce")
        if numeric.notna().mean() >= .98:
            return numeric.to_numpy(dtype=float), "numeric_period"
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            parsed = pd.to_datetime(series, errors="coerce", utc=True, format="mixed")
        if parsed.notna().mean() < .98:
            return None, "unparseable"
    values = parsed.astype("int64").to_numpy(dtype=float)
    values[parsed.isna().to_numpy()] = np.nan
    return values, "datetime"


def _temporal_signals(task: TaskData, metadata: dict[str, dict[str, str]]) -> list[dict[str, Any]]:
    signals = []
    forecast = _forecast_requested(task.description)
    for column in task.X.columns:
        confidence, reason = _temporal_semantics(column, metadata.get(column, {}))
        if not confidence:
            continue
        train_time, representation = _time_values(task.X[column])
        test_time, test_representation = _time_values(task.X_test[column])
        if train_time is None or test_time is None or representation != test_representation:
            continue
        train_valid, test_valid = np.isfinite(train_time), np.isfinite(test_time)
        if train_valid.mean() < .98 or test_valid.mean() < .98:
            continue
        tr, te = train_time[train_valid], test_time[test_valid]
        unique = np.unique(tr)
        if len(unique) < 2:
            continue
        shifted = bool(te.min() > tr.max())
        moderate = len(unique) <= min(500, max(24, int(.2 * len(tr))))
        eligible = shifted and (moderate or representation == "datetime")
        if forecast and representation == "datetime":
            eligible = True
        signals.append({
            "column": column, "semantic_confidence": confidence, "reason": reason,
            "representation": representation, "train_unique": len(unique),
            "train_min": float(tr.min()), "train_max": float(tr.max()),
            "test_min": float(te.min()), "test_max": float(te.max()),
            "test_entirely_after_train": shifted, "moderate_cardinality": moderate,
            "forecast_requested": forecast, "eligible": eligible,
            "train_missing": int((~train_valid).sum()), "test_missing": int((~test_valid).sum()),
        })
    return sorted(signals, key=lambda row: (row["eligible"], row["semantic_confidence"], row["test_entirely_after_train"]), reverse=True)


def _build_profile(task: TaskData, metadata: dict[str, dict[str, str]]) -> dict[str, Any]:
    X, test = task.X, task.X_test
    train_hash, test_hash = _row_hashes(X), _row_hashes(test)
    unique_hashes, counts = np.unique(train_hash, return_counts=True)
    seen = np.isin(test_hash, unique_hashes)
    conflict = (pd.DataFrame({"group": train_hash, "target": task.y}).groupby("group")["target"].nunique()
                if task.y is not None else pd.Series(dtype=int))
    cats = [col for col in X if not pd.api.types.is_numeric_dtype(X[col]) or _dtype(metadata.get(col, {})) in _CATEGORY_TYPES]
    numeric_shift, categorical_shift = [], []
    for col in X:
        if col in cats:
            known = pd.Index(X[col].dropna().unique())
            unknown = test[col].notna() & ~test[col].isin(known)
            categorical_shift.append({"column": col, "train_unique": int(len(known)),
                                      "test_unique": int(test[col].nunique()), "unseen_test_fraction": float(unknown.mean())})
        else:
            tr = pd.to_numeric(X[col], errors="coerce").replace([np.inf, -np.inf], np.nan).dropna()
            te = pd.to_numeric(test[col], errors="coerce").replace([np.inf, -np.inf], np.nan).dropna()
            if len(tr) and len(te):
                scale = float(tr.quantile(.75) - tr.quantile(.25))
                if scale <= 0:
                    scale = float(tr.std()) if len(tr) > 1 else 0
                median_shift = abs(float(te.median() - tr.median())) / max(scale, 1e-12)
                numeric_shift.append({"column": col, "train_min": float(tr.min()), "train_max": float(tr.max()),
                                      "train_median": float(tr.median()), "test_median": float(te.median()),
                                      "standardized_median_shift": min(median_shift, 1e9),
                                      "outside_train_range_fraction": float(((te < tr.min()) | (te > tr.max())).mean())})
    if task.task_type == "classification":
        counts_by_class = np.bincount(task.y, minlength=len(task.classes))
        target_summary = {"type": task.task_type, "n_classes": len(task.classes), "class_counts": [
            {"class_index": i, "class_label": label, "count": int(counts_by_class[i])} for i, label in enumerate(task.classes)
        ]}
    elif task.y is not None:
        target_summary = {"type": task.task_type, "mean": float(task.y.mean()), "std": float(task.y.std()),
                          "quantiles": {str(q): float(np.quantile(task.y, q)) for q in (0, .01, .1, .5, .9, .99, 1)}}
    else:
        target_summary = {"type": task.task_type, "labels_available": False}
    sampled_columns = list(dict.fromkeys(cats[:4] + list(X.columns)))[:12]
    feature_samples = X.loc[:, sampled_columns].head(3).copy()
    for col in feature_samples:
        if not pd.api.types.is_numeric_dtype(feature_samples[col]):
            feature_samples[col] = feature_samples[col].map(lambda value: str(value)[:100] if pd.notna(value) else None)
    profile = {
        "task_type": task.task_type, "metric": task.metric, "target": task.target,
        "n_train": len(task.train), "n_test": len(task.test), "n_features": len(X.columns),
        "rows": {"train": len(task.train), "test": len(task.test)},
        "id_columns": task.id_columns, "columns": list(X.columns),
        "dtypes": {col: str(X[col].dtype) for col in X}, "categorical_columns": cats,
        "missing": {col: {"train_fraction": float(X[col].isna().mean()), "test_fraction": float(test[col].isna().mean())} for col in X},
        "target_summary": target_summary,
        "duplicates": {"train_duplicate_rows": int(len(X) - len(unique_hashes)),
                       "train_rows_in_duplicate_groups": int(counts[counts > 1].sum()),
                       "unique_train_feature_rows": int(len(unique_hashes)),
                       "conflicting_target_groups": int((conflict > 1).sum()),
                       "test_seen_in_train_count": int(seen.sum()), "test_seen_in_train_fraction": float(seen.mean())},
        "shift": {"numeric": sorted(numeric_shift, key=lambda item: item["standardized_median_shift"], reverse=True)[:20],
                  "categorical": sorted(categorical_shift, key=lambda item: item["unseen_test_fraction"], reverse=True)[:20]},
        "temporal_signals": _temporal_signals(task, metadata),
        "group_signals": [{"column": name, "role": _role(meta)} for name, meta in metadata.items()
                          if _role(meta) in {"group", "group_id", "entity", "entity_id"}],
        "dictionary": task.dictionary.to_dict("records"),
        "feature_sample_records": feature_samples.to_dict("records"),
        "output_kind": task.output_kind, "positive_class": task.positive_class,
        "task_metadata": task.task_metadata, "text_columns": task.task_metadata.get("text_columns", []),
        "ignored_test_columns": [col for col in task.test if col not in X.columns and col not in task.id_columns],
    }
    return _safe(profile)


def _stratified_indices(y: np.ndarray, fraction: float, seed: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    train, valid = [], []
    for label in np.unique(y):
        rows = np.flatnonzero(y == label)
        rng.shuffle(rows)
        n_valid = min(len(rows) - 1, max(1, round(len(rows) * fraction))) if len(rows) >= 2 else 0
        valid.extend(rows[:n_valid])
        train.extend(rows[n_valid:])
    if not valid:
        raise ValueError("No validation split can keep every class represented in training.")
    return np.sort(np.asarray(train, dtype=np.int64)), np.sort(np.asarray(valid, dtype=np.int64))


def _group_split(task: TaskData, groups: np.ndarray, fraction: float, seed: int) -> tuple[np.ndarray, np.ndarray, str]:
    n_groups = len(np.unique(groups))
    if n_groups < 2:
        raise ValueError("All rows have identical features; no duplicate-disjoint validation is possible.")
    k = min(n_groups, max(2, min(10, round(1 / fraction))))
    options = []
    if task.task_type == "classification":
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", UserWarning)
                splitter = StratifiedGroupKFold(n_splits=k, shuffle=True, random_state=seed)
                for train_idx, valid_idx in splitter.split(np.zeros(len(groups)), task.y, groups):
                    options.append((train_idx, valid_idx, "stratified_group"))
        except ValueError:
            pass
    if not options:
        splitter = GroupShuffleSplit(n_splits=12, test_size=fraction, random_state=seed)
        options = [(tr, va, "group_random") for tr, va in splitter.split(np.zeros(len(groups)), task.y, groups)]
    best = None
    for train_idx, valid_idx, kind in options:
        train_idx, valid_idx = np.asarray(train_idx), np.asarray(valid_idx)
        if task.task_type == "classification":
            missing = np.setdiff1d(np.unique(task.y), np.unique(task.y[train_idx]))
            if len(missing):
                move_groups = np.unique(groups[valid_idx[np.isin(task.y[valid_idx], missing)]])
                move = np.isin(groups[valid_idx], move_groups)
                train_idx = np.concatenate((train_idx, valid_idx[move]))
                valid_idx = valid_idx[~move]
        if not len(train_idx) or not len(valid_idx):
            continue
        loss = abs(len(valid_idx) / len(groups) - fraction)
        if task.task_type == "classification":
            full_counts = np.bincount(task.y, minlength=len(task.classes))
            val_counts = np.bincount(task.y[valid_idx], minlength=len(task.classes))
            if task.metric in {"macro_f1", "balanced_accuracy", "f1", "roc_auc", "pr_auc"}:
                expected = full_counts * fraction
                relative_deviation = np.abs(val_counts - expected) / np.maximum(expected, 1)
                loss = loss / fraction + float(relative_deviation.mean())
                loss += 2 * float(np.mean((val_counts == 0) & (full_counts > 0)))
            else:
                full_dist = full_counts / len(task.y)
                val_dist = val_counts / len(valid_idx)
                loss += float(np.abs(full_dist - val_dist).mean())
        if best is None or loss < best[0]:
            best = (loss, np.sort(train_idx.astype(np.int64)), np.sort(valid_idx.astype(np.int64)), kind)
    if best is None:
        raise ValueError("Could not form a non-empty duplicate-disjoint split with all classes in training.")
    return best[1], best[2], best[3]


def make_split(
    task: TaskData, seed: int = 2026, valid_fraction: float = .2,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Prefer forward-time shift, then declared/duplicate groups, then random split.

    Temporal boundaries are never weakened to restore class balance. For a very
    large final period, validation is sampled within that period and remaining
    late rows are explicitly excluded, never put into the earlier training set.
    Declared supervised groups are excluded from predictors. Their transitive
    union with duplicate rows stays intact; temporal splits purge earlier rows
    connected to validation groups instead of replacing the temporal boundary.
    """
    if not 0 < valid_fraction < .5:
        raise ValueError("valid_fraction must lie strictly between zero and 0.5.")
    if (task.y is not None and len(task.X) != len(task.y)) or len(task.X) < 3:
        raise ValueError("At least three aligned training rows are needed for validation.")
    metadata = _metadata(task.dictionary)
    groups = _row_hashes(task.X)
    declared_components = None
    if task.task_type in {"regression", "classification"} and task.groups is not None:
        if len(task.groups) != len(task.X):
            raise ValueError("Declared group values must align with training rows")
        from frankenml_validation import _components
        declared_components, _ = _components(task.X, task.groups)
    signals = _temporal_signals(task, metadata)
    selected = next((signal for signal in signals if signal["eligible"]), None)
    details: dict[str, Any] = {}
    if task.task_type == "ranking":
        if task.groups is None or len(np.unique(task.groups)) < 2:
            raise ValueError("Ranking validation needs at least two distinct queries")
        train_idx, valid_idx = next(GroupShuffleSplit(n_splits=1, test_size=valid_fraction,
                                                      random_state=seed).split(task.X, groups=task.groups))
        train_idx, valid_idx = np.sort(train_idx), np.sort(valid_idx)
        kind = "query_group_holdout"
        details.update(group_column=task.task_metadata["group_column"],
                       train_queries=len(np.unique(task.groups[train_idx])), valid_queries=len(np.unique(task.groups[valid_idx])),
                       query_overlap=len(np.intersect1d(task.groups[train_idx], task.groups[valid_idx])))
    elif selected is not None:
        values, _ = _time_values(task.X[selected["column"]])
        finite = np.isfinite(values)
        if selected["moderate_cardinality"]:
            cutoff = float(np.max(values[finite]))
            kind = "temporal_last_period"
        else:
            ordered = np.sort(values[finite])
            cutoff = float(ordered[min(len(ordered) - 1, int((1 - valid_fraction) * len(ordered)))])
            kind = "temporal_holdout"
        train_idx = np.flatnonzero(finite & (values < cutoff))
        valid_idx = np.flatnonzero(finite & (values >= cutoff))
        if len(valid_idx) > len(values) / 2:
            cap = min(len(valid_idx), max(1, math.ceil(len(values) * valid_fraction)))
            valid_idx = np.sort(np.random.default_rng(seed).choice(valid_idx, cap, replace=False))
            details["validation_capped_within_future_period"] = True
        if not len(train_idx) or not len(valid_idx):
            raise ValueError("The detected temporal boundary does not leave both train and validation rows.")
        if declared_components is not None:
            overlap = np.isin(declared_components[train_idx], np.unique(declared_components[valid_idx]))
            details["training_rows_purged_for_declared_groups"] = int(overlap.sum())
            train_idx = train_idx[~overlap]
            if not len(train_idx):
                raise ValueError("Temporal boundary leaves no declared-group-disjoint training rows; no random fallback")
        details.update({"column": selected["column"], "cutoff": cutoff,
                        "signal": selected, "train_time_max": float(values[train_idx].max()),
                        "valid_time_min": float(values[valid_idx].min())})
    elif declared_components is not None:
        if len(np.unique(declared_components)) < 2:
            raise ValueError("Declared groups and feature duplicates form one component; no group-disjoint validation is possible")
        train_idx, valid_idx, strategy = _group_split(task, declared_components, valid_fraction, seed)
        kind = "declared_group_holdout"
        details["split_strategy"] = strategy
    elif len(np.unique(groups)) < len(groups):
        train_idx, valid_idx, kind = _group_split(task, groups, valid_fraction, seed)
        details["group_definition"] = "hash_of_all_non_identifier_features"
        details["n_groups"] = int(len(np.unique(groups)))
    elif task.task_type == "classification":
        train_idx, valid_idx = _stratified_indices(task.y, valid_fraction, seed)
        kind = "stratified_random"
    else:
        train_idx, valid_idx = train_test_split(np.arange(len(task.X)), test_size=valid_fraction, random_state=seed)
        train_idx, valid_idx = np.sort(train_idx), np.sort(valid_idx)
        kind = "random"
    train_idx, valid_idx = np.asarray(train_idx, dtype=np.int64), np.asarray(valid_idx, dtype=np.int64)
    if declared_components is not None:
        group_overlap = int(len(np.intersect1d(task.groups[train_idx], task.groups[valid_idx])))
        component_overlap = int(len(np.intersect1d(declared_components[train_idx], declared_components[valid_idx])))
        if group_overlap or component_overlap:
            raise RuntimeError("Validation violates declared group/duplicate boundaries")
        details.update(group_column=task.task_metadata["group_column"],
                       group_definition="connected_components_of_declared_group_and_exact_predictor_duplicates",
                       n_components=int(len(np.unique(declared_components))),
                       train_groups=int(len(np.unique(task.groups[train_idx]))),
                       valid_groups=int(len(np.unique(task.groups[valid_idx]))),
                       group_overlap=group_overlap, component_overlap=component_overlap)
    duplicate_overlap = int(len(np.intersect1d(groups[train_idx], groups[valid_idx])))
    if duplicate_overlap and task.task_type != "ranking":
        raise RuntimeError("Validation has exact feature duplicates across its training boundary.")
    digest = hashlib.sha256()
    for array in (train_idx, valid_idx, groups):
        digest.update(np.ascontiguousarray(array).tobytes())
    if declared_components is not None:
        digest.update(np.ascontiguousarray(declared_components).tobytes())
    digest.update(json.dumps(list(task.X.columns), ensure_ascii=False).encode())
    info = {
        "kind": kind, "seed": int(seed), "requested_valid_fraction": float(valid_fraction),
        "valid_fraction": float(len(valid_idx) / len(task.X)),
        "n_train": int(len(train_idx)), "n_valid": int(len(valid_idx)),
        "excluded_rows": int(len(task.X) - len(train_idx) - len(valid_idx)),
        "split_hash": digest.hexdigest()[:24], "duplicate_overlap": duplicate_overlap,
        "details": details,
    }
    if task.task_type == "classification":
        train_counts = np.bincount(task.y[train_idx], minlength=len(task.classes))
        valid_counts = np.bincount(task.y[valid_idx], minlength=len(task.classes))
        info["class_distributions"] = {"train": train_counts.tolist(), "validation": valid_counts.tolist()}
        info["missing_train_classes"] = np.flatnonzero(train_counts == 0).tolist()
        info["missing_validation_classes"] = np.flatnonzero(valid_counts == 0).tolist()
    elif task.y is not None:
        info["target_distribution"] = {
            part: {"mean": float(task.y[index].mean()), "std": float(task.y[index].std())}
            for part, index in (("train", train_idx), ("validation", valid_idx))
        }
    return train_idx, valid_idx, _safe(info)
